"""独立七网络训练与滚动回测。仅依赖比赛数据、本项目 demand.py 和 experts.py。"""
import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from experiments.demand import History, DemandNet, WindowGate, predict
from experiments.experts import signals, learn, correct

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "store-sales-time-series-forecasting"


class RetailNet(nn.Module):
    """共享输入接口，各子类分别初始化并独立训练。"""

    def __init__(self, stores, families, features, calendar):
        super().__init__()
        self.store = nn.Embedding(stores, 12)
        self.family = nn.Embedding(families, 12)
        self.context = nn.Linear(calendar + 12, 32)
        self.opening = nn.Linear(32, 1)
        self.local = nn.Linear(features + 12, 32)
        self.out = nn.Sequential(nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, x, calendar, store):
        c = F.silu(self.context(torch.cat([calendar, self.store(store)], -1)))
        f = self.family.weight.expand(len(x), -1, -1)
        z = self.local(torch.cat([x, f], -1))
        hidden = self.interact(z, c[:, None], x)
        delta = self.out(hidden).squeeze(-1)
        return self.opening(c), F.softplus(x[..., 15] + delta, beta=4)


class CrossNet(RetailNet):
    """显式学习门店日历与品类属性的乘积交互。"""
    def interact(self, z, c, x):
        return z + c + z * c


class BasketNet(RetailNet):
    """汇总全店品类的平均和峰值信号，反映共同客流变化。"""
    def __init__(self, *args):
        super().__init__(*args)
        self.pool = nn.Linear(64, 32)

    def interact(self, z, c, x):
        basket = torch.cat([z.mean(1), z.amax(1)], -1)
        return z + c + self.pool(basket)[:, None]


class AttentionNet(RetailNet):
    """通过品类间注意力学习不同商品的联动。"""
    def __init__(self, *args):
        super().__init__(*args)
        self.attn = nn.MultiheadAttention(32, 4, batch_first=True)
        self.norm = nn.LayerNorm(32)

    def interact(self, z, c, x):
        related, _ = self.attn(z + c, z, z, need_weights=False)
        return self.norm(z + c + related)


class ScaleNet(RetailNet):
    """按同星期、近月、近周的顺序递归整合三个尺度的统计量。"""
    def __init__(self, *args):
        super().__init__(*args)
        self.gru = nn.GRU(3, 32, batch_first=True)

    def interact(self, z, c, x):
        windows = x[..., 6:15].reshape(-1, 3, 3).flip(1)
        _, state = self.gru(windows)
        return z + c + state.reshape_as(z)


class PromoNet(RetailNet):
    """利用促销强度及排期变化控制促销分支的贡献。"""
    def __init__(self, *args):
        super().__init__(*args)
        self.gate = nn.Linear(6, 32)
        self.effect = nn.Linear(32, 32)

    def interact(self, z, c, x):
        return z + c + self.gate(x[..., :6]).sigmoid() * self.effect(F.silu(z))


MODELS = [DemandNet, WindowGate, CrossNet, BasketNet, AttentionNet, ScaleNet, PromoNet]


def prepare(train, future, stores, holidays, days):
    start = future.date.min()
    dates = pd.date_range(start - pd.Timedelta(days=days + 71), periods=days + 87)
    past = train.loc[(train.date >= dates[0]) & (train.date < start)]
    rows = pd.concat([past, future.drop(columns="sales", errors="ignore")])
    keys = ["date", "store_nbr", "family"]
    rows = rows.set_index(keys, verify_integrity=True).sort_index()
    raw = rows.onpromotion.copy()
    # 以最近十二周同星期的门店促销总量分布识别全链异常。
    totals = raw.groupby(level=keys[:2]).sum().unstack()
    for day in dates[-16:]:
        ref = day - pd.to_timedelta(7 * np.arange(1, 13), unit="D")
        typical = totals.reindex(ref).median()
        current = totals.loc[day]
        ratio = (current + 1) / (typical + 1)
        if (ratio > 1.6).mean() > 0.8:
            replacement = raw.loc[raw.index.get_level_values(0).isin(ref)].groupby(level=keys[1:]).median()
            rows.loc[day, "onpromotion"] = replacement.reindex(rows.loc[day].index).to_numpy()
    hist = History(rows, dates, len(dates)-16, stores, holidays, raw)
    ordered = future.set_index(keys).loc[hist.index[-len(future):]]
    return hist, ordered


def run(args):
    torch.set_num_threads(2)
    digest = hashlib.sha256()
    for path in [Path(__file__), ROOT / "experiments" / "demand.py", ROOT / "experiments" / "experts.py", *sorted(DATA.glob("*.csv"))]:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    out = ROOT / "outputs-seven" / f"{digest.hexdigest()[:10]}_{args.days}_{args.steps}_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    train, test, holidays = [pd.read_csv(DATA / name, parse_dates=["date"])
                             for name in ("train.csv", "test.csv", "holidays_events.csv")]
    stores = pd.read_csv(DATA / "stores.csv")
    sample = pd.read_csv(DATA / "sample_submission.csv")
    samples, errors, report = [], [], []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for fold in range(args.folds, -1, -1):
        start = test.date.min() - pd.Timedelta(days=16 * fold)
        future = train.loc[(train.date >= start) & (train.date < start + pd.Timedelta(days=16))] if fold else test
        hist, ordered = prepare(train, future, stores, holidays, args.days)
        shape = (16, len(hist.stores), len(hist.families))
        preds = {}
        for j, model in enumerate(MODELS):
            name = model.__name__
            path = out / f"{start.date()}_{name}.npy"
            print(start.date(), name, "读取缓存" if path.exists() else "开始训练", flush=True)
            if path.exists():
                pred = np.load(path, allow_pickle=False)
            else:
                pred = predict(hist, args.days, args.steps, args.seed + j, device,
                               gated=model is not DemandNet, factory=model).reshape(shape)
            if pred.shape != shape or not np.isfinite(pred).all() or pred.min() < 0:
                raise ValueError(f"{name} 的预测结果无效，请检查训练或缓存。")
            if not path.exists():
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp, pred)
                tmp.replace(path)
            preds[name] = pred
        base = np.mean(list(preds.values()), axis=0)
        panel = SimpleNamespace(test_start=hist.cutoff, sales=np.expm1(hist.logs), promos=np.expm1(hist.promo))
        sig = signals(panel, base)
        preds["mean"] = base
        if samples:
            coef = learn(samples, errors)
            preds["corrected"] = correct(base, sig, coef)
        if fold:
            truth = np.log1p(ordered.sales.to_numpy()).reshape(shape)
            report.append({"start": str(start.date()), **{
                k: np.sqrt(np.mean((v - truth)**2)) for k, v in preds.items()}})
            samples.append(sig)
            errors.append(truth - base)
            print(report[-1], flush=True)
            pd.DataFrame(report).to_csv(out / "validation.csv", index=False)
        else:
            use = all(r["corrected"] < r["mean"] - 1e-6 for r in report[-2:])
            selected = "corrected" if use else "mean"
            pd.DataFrame(coef, columns=["local", "pooled"]).to_csv(out / "weights.csv", index_label="group")
            for name in ["mean", "corrected"]:
                values = pd.Series(np.expm1(preds[name].ravel()), index=ordered.id)
                sample["sales"] = sample.id.map(values)
                if not np.isfinite(sample.sales).all() or len(sample) != len(test):
                    raise ValueError("提交编号或销量异常。")
                sample.to_csv(out / f"submission_{name}.csv", index=False)
            (out / "submission.csv").write_bytes((out / f"submission_{selected}.csv").read_bytes())
            print("推荐方案", selected, out / "submission.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=4200)
    parser.add_argument("--days", type=int, default=660)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--folds", type=int, default=3)
    args = parser.parse_args()
    if not 3 <= args.folds <= 6 or not 84 <= args.days <= 1400 or args.steps < 1 or args.seed < 0:
        parser.error("回测窗口须为三至六个，历史天数为84至1400，训练步数为正，种子非负。")
    run(args)
