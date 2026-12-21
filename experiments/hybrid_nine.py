"""混合九网络销量预测，使用滚动回测选择时间卷积和门店图网络的融合权重。"""
import argparse
import hashlib
import sys
import json

import numpy as np
import pandas as pd
import torch

from . import nine
from experiments.adaptive import forecast_logs, historical_panel
from neural_refit import ROOT, DATA, cache_root, NOTEBOOK, VERSION


ORIGINAL = "0f084367dccf0eb57d272332ca0cf783f269ac27e2b5708338056d9fd1ef74db"


def editable_config():
    folder = ROOT / "reference_models"
    sys.path.insert(0, str(folder))
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config["weights"] = np.asarray(config["weights"])
    digest = hashlib.sha256()
    for path in sorted([*folder.glob("*.py"), folder / "config.json"]):
        digest.update(path.name.encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    if digest.hexdigest() == ORIGINAL and NOTEBOOK.exists() and hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest() == VERSION:
        return config, None
    return config, digest


def choose(history):
    # 对数空间的预测差作为两个解释变量，按早期窗口误差选择不超过两成的修正量。
    x = np.concatenate([d.reshape(-1, 2) for d, _ in history])
    y = np.concatenate([r.ravel() for _, r in history])
    gram = x.T @ x / len(y) + 0.003 * np.eye(2)
    rhs = x.T @ y / len(y)
    grid = np.array([(i, j) for i in range(21) for j in range(21-i)]) / 100
    return grid[np.argmin(((grid @ gram) * grid).sum(1) - 2 * grid @ rhs)]


def extra(hist, stores, args, folder, date, shape):
    values = []
    for name in ("TCN", "GNN"):
        path = folder / f"{date}_{name}.npy"
        print(date, name, "读取缓存" if path.exists() else "开始训练", flush=True)
        if path.exists():
            v = np.load(path, allow_pickle=False)
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            v = nine.fit(hist, stores, args, name == "GNN", device)
        if v.shape != shape or not np.isfinite(v).all() or v.min() < 0:
            raise ValueError(f"{name} 的预测异常。")
        if not path.exists():
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, v)
            tmp.replace(path)
        values.append(v)
    return np.stack(values, axis=-1)


def run(config, args):
    from forecast import load_panel, write_submission

    torch.set_num_threads(2)
    panel = load_panel(DATA)
    ref = cache_root(panel, config, args.source_hash)
    offsets = list(range(0, 5000, 1000))
    train, test, holidays = [pd.read_csv(DATA / name, parse_dates=["date"])
                             for name in ("train.csv", "test.csv", "holidays_events.csv")]
    stores = pd.read_csv(DATA / "stores.csv")
    # 与独立九网络版本共用新增模型缓存，不需要训练独立七网络。
    digest = hashlib.sha256()
    for path in [ROOT / "experiments" / "seven.py", ROOT / "experiments" / "demand.py", ROOT / "experiments" / "experts.py", *sorted(DATA.glob("*.csv"))]:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    key = f"{digest.hexdigest()[:10]}_{args.days}_4200_{args.seed}"
    digest.update((ROOT / "experiments" / "nine.py").read_bytes())
    folder = ROOT / "outputs-nine" / key / f"{digest.hexdigest()[:8]}_{args.extra_steps}"
    folder.mkdir(parents=True, exist_ok=True)
    out = ROOT / "outputs-hybrid-nine" / ref.name / key / folder.name / f"cv{args.cv_seeds}"
    out.mkdir(parents=True, exist_ok=True)
    history, scores = [], []
    for fold in range(4, -1, -1):
        cut = panel.test_start - 16 * fold
        date = str(panel.dates[cut])
        start = pd.Timestamp(date)
        print("预测窗口", date, flush=True)
        if fold:
            masked, truth = historical_panel(panel, cut)
            logs = forecast_logs(masked, config, offsets[:args.cv_seeds], ref / "history" / date)
            future = train.loc[(train.date >= start) & (train.date < start + pd.Timedelta(days=16))]
        else:
            logs = forecast_logs(panel, config, offsets, ref)
            future = test
        base = (logs * config["weights"]).sum(-1)
        hist, ordered = nine.prepare(train, future, stores, holidays, args.days)
        if not np.array_equal(hist.stores, panel.stores) or not np.array_equal(hist.families, panel.families):
            raise ValueError("门店或品类顺序不一致。")
        if fold and not np.allclose(np.log1p(ordered.sales.to_numpy()).reshape(base.shape), truth):
            raise ValueError("验证数据顺序不一致。")
        diff = extra(hist, stores, args, folder, date, base.shape) - base[..., None]
        if len(history) >= 2:
            weights = choose(history)
            candidate = base + diff @ weights
        if fold:
            if len(history) >= 2:
                scores.append(dict(start=date, fixed=np.sqrt(np.mean((truth-base)**2)),
                                   hybrid=np.sqrt(np.mean((truth-candidate)**2)),
                                   tcn=weights[0], gnn=weights[1]))
                pd.DataFrame(scores).to_csv(out / "validation.csv", index=False)
                print(scores[-1], flush=True)
            history.append((diff, truth-base))
    use = all(r["hybrid"] < r["fixed"] - 1e-6 for r in scores) and weights.sum() > 0
    pd.DataFrame([dict(reference=1-weights.sum(), tcn=weights[0], gnn=weights[1],
                       recommended=bool(use))]).to_csv(out / "weights.csv", index=False)
    for name, pred in [("fixed", base), ("hybrid", candidate)]:
        path = out / f"submission_{name}.csv"
        write_submission(panel, np.expm1(pred).reshape(16, -1), path)
    if use:
        print("建议尝试", out / "submission_hybrid.csv")
    else:
        print("未获得连续改善或修正权重为零，保留原五种子成绩，无需重复提交。", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra-steps", type=int, default=4200, help="两个新增网络的训练步数")
    parser.add_argument("--cv-seeds", type=int, default=1, choices=range(1, 6), help="每个历史窗口的参考种子数")
    parser.set_defaults(days=660, seed=2026)
    args = parser.parse_args()
    if args.extra_steps < 1:
        parser.error("训练步数必须为正整数。")
    config, args.source_hash = editable_config()
    run(config, args)
