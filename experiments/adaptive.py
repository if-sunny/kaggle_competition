"""用连续的历史窗口验证品类权重与分段权重，独立保存候选提交。"""
import argparse
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neural_refit import DATA, ROOT, cache_root, predictions, prepare


def project(v):
    """把每行权重投影到非负、和为一的集合。"""
    ordered = np.sort(v, axis=1)[:, ::-1]
    shift = (np.cumsum(ordered, axis=1) - 1) / np.arange(1, v.shape[1] + 1)
    return np.maximum(v - shift.max(axis=1, keepdims=True), 0)


def fit_weights(x, y, prior, penalty):
    # 以原有权重为中心做正则化，避免少数异常销量主导权重。
    n = np.prod(x.shape[:3])
    gram = np.einsum("wdsfi,wdsfj->fij", x, x) / n
    rhs = np.einsum("wdsfi,wdsf->fi", x, y) / n
    # 各网络共享的销量水平不影响权重选择，中心化后迭代更快。
    k = prior.shape[1]
    center = np.eye(k) - 1 / k
    b = (rhs - gram.mean(axis=2)) @ center + penalty * prior
    a = center @ gram @ center + penalty * np.eye(k)
    step = 1 / np.linalg.eigvalsh(a)[:, -1:]
    w = prior.copy()
    for _ in range(300):
        new = project(w - step * (np.einsum("fij,fj->fi", a, w) - b))
        if np.max(np.abs(w - new)) < 1e-8:
            break
        w = new
    return w


def variants(x, y, prior):
    days = x.shape[1]
    family = fit_weights(x, y, prior, 0.015)
    split = np.empty((days, *prior.shape))
    for part in (slice(0, days // 2), slice(days // 2, days)):
        split[part] = fit_weights(x[:, part], y[:, part], family, 0.04)
    return {"fixed": np.repeat(prior[None], days, axis=0),
            "family": np.repeat(family[None], days, axis=0), "split": split}


def blend(x, weights):
    return np.einsum("dsfm,dfm->dsf", x, weights)


def evaluate(x, y, prior, dates, samples=None):
    # 每次只使用该窗口之前的预测和真实标签，最后两窗用于比较方案。
    rows = []
    for i in range(len(x) - 2, len(x)):
        for name, w in variants(x[:i], y[:i], prior).items():
            err = blend(x[i], w) - y[i]
            rows.append(dict(start=dates[i], model=name, rmsle=np.sqrt(np.mean(err ** 2))))
        if samples:
            from experiments.experts import learn, correct
            base = (x * prior).sum(-1)
            coef = learn(samples[:i], y[:i] - base[:i])
            err = correct(base[i], samples[i], coef) - y[i]
            rows.append(dict(start=dates[i], model="experts", rmsle=np.sqrt(np.mean(err ** 2))))
    scores = pd.DataFrame(rows).pivot(index="start", columns="model", values="rmsle")
    eligible = [name for name in scores if (scores[name] < scores.fixed - 1e-6).all()]
    best = min(eligible, key=lambda name: (scores[name] ** 2).mean(), default="fixed")
    return scores, best


def forecast_logs(panel, config, offsets, cache):
    for logs, active in predictions(panel, config, offsets, cache):
        result = logs * active[:, :, None, None]
    if not np.isfinite(result).all() or result.min() < 0:
        raise ValueError("预测值无效，请检查营业概率和模型缓存。")
    return result


def historical_panel(panel, start):
    # 保留已知的促销排期，物理屏蔽验证起点之后的销售记录。
    end = start + panel.horizon
    sales = panel.sales[:end].copy()
    truth = sales[start:].astype(float)
    if not np.isfinite(truth).all() or (truth < 0).any():
        raise ValueError("验证窗口含缺失或负销量，请调整窗口数量。")
    sales[start:] = np.nan
    masked = replace(panel, dates=panel.dates[:end], test_start=start, sales=sales,
                     promos=panel.promos[:end].copy())
    return masked, np.log1p(truth).reshape(panel.horizon, len(panel.stores), -1)


def check_promotions(panel):
    """模拟预测首日全链排期丢失和第十四天单店排期丢失。"""
    from deep_schedule import HistoricalSchedules
    from promotion_schedule import weekday_schedule

    start = panel.test_start
    counts = panel.promos.copy().reshape(len(panel.dates), len(panel.stores), -1)
    tasks = [(start, np.arange(len(panel.stores)), True),
             (start + 13, np.flatnonzero(panel.stores == 8), False)]
    truths = []
    for day, stores, _ in tasks:
        truths.append(counts[day, stores].copy())
        counts[day, stores] = 0
    masked = replace(panel, promos=counts.reshape(panel.promos.shape))
    hist = HistoricalSchedules(masked, DATA, start)
    models = [hist.train(seed=seed) for seed in (923, 1923, 2923)]
    rows = []
    for (day, stores, whole), truth in zip(tasks, truths):
        estimates = [hist.reconstruct(model, day, stores, whole) for model in models]
        neural = estimates[0]
        averaged = np.expm1(np.mean(np.log1p(estimates), axis=0))
        weekday = weekday_schedule(counts, day, len(counts))[stores]
        for name, estimate in (("neural", neural), ("weekday", weekday), ("three_seeds", averaged)):
            err = np.log1p(estimate) - np.log1p(truth)
            rows.append(dict(date=str(panel.dates[day]), scenario="chain" if whole else "store8",
                             method=name, promo_rmsle=np.sqrt(np.mean(err ** 2))))
    return rows


def run(config, args):
    from forecast import load_panel, write_submission

    torch.set_num_threads(2)
    panel = load_panel(DATA)
    cache = cache_root(panel, config)
    offsets = args.offsets
    cv = offsets[:args.cv_seeds]
    tag = "_".join(map(str, offsets))
    out = ROOT / "outputs-adaptive" / cache.name / f"folds{args.folds}_cv{len(cv)}_seeds_{tag}"
    if args.experts:
        from experiments.experts import signals, learn, correct
        out = out / "experts"
    out.mkdir(parents=True, exist_ok=True)
    if args.promo_check:
        rows = []
        for i in range(args.folds, 0, -1):
            masked, _ = historical_panel(panel, panel.test_start - i * panel.horizon)
            rows.extend(check_promotions(masked))
        report = pd.DataFrame(rows)
        report.to_csv(out / "promotions.csv", index=False)
        print("促销数量修复误差，不代表销量成绩", report.to_string(index=False), out, sep="\n")
        return
    dates, xs, ys, samples = [], [], [], []
    for i in range(args.folds, 0, -1):
        start = panel.test_start - i * panel.horizon
        date = str(panel.dates[start])
        print(f"历史验证从 {date} 开始，使用 {len(cv)} 组种子", flush=True)
        masked, truth = historical_panel(panel, start)
        xs.append(forecast_logs(masked, config, cv, cache / "history" / date))
        if args.experts:
            samples.append(signals(masked, (xs[-1] * config["weights"]).sum(-1)))
        ys.append(truth)
        dates.append(date)

    x, y = np.stack(xs), np.stack(ys)
    scores, best = evaluate(x, y, config["weights"], dates, samples)
    scores.to_csv(out / "validation.csv")
    print("验证结果，数值越小越好", scores.to_string(), sep="\n", flush=True)
    print("开始生成正式预测，已有网络会直接读取缓存。", flush=True)
    test = forecast_logs(panel, config, offsets, cache)
    if args.experts:
        coef = learn(samples, y - (x * config["weights"]).sum(-1))
        base = (test * config["weights"]).sum(-1)
        updated = correct(base, signals(panel, base), coef)
        pd.DataFrame(coef, columns=["local", "pooled"]).to_csv(out / "expert_weights.csv", index_label="group")
        tmp = out / "experts.tmp"
        write_submission(panel, np.expm1(updated).reshape(panel.horizon, -1), tmp)
        tmp.replace(out / "submission_experts.csv")
    for name, weights in variants(x, y, config["weights"]).items():
        frame = pd.DataFrame(weights.reshape(-1, len(config["models"])), columns=config["models"])
        frame.insert(0, "family", np.tile(panel.families, panel.horizon))
        frame.insert(0, "day", np.repeat(np.arange(1, panel.horizon + 1), len(panel.families)))
        frame.to_csv(out / f"weights_{name}.csv", index=False)
        pred = np.expm1(blend(test, weights)).reshape(panel.horizon, -1)
        tmp = out / f"{name}.tmp"
        write_submission(panel, pred, tmp)
        tmp.replace(out / f"submission_{name}.csv")
    print("按历史表现推荐", out / f"submission_{best}.csv")
    if best == "fixed":
        print("新权重未连续胜出。若已提交过同种子的固定融合版，无需重复提交。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", action="store_true", help="加入同星期相似日和跨店趋势残差修正")
    parser.add_argument("--promo-check", action="store_true", help="仅验证促销数量修复，不训练销量网络")
    parser.add_argument("--folds", type=int, default=4, help="连续历史窗口数量，默认四个")
    parser.add_argument("--offsets", type=int, nargs="+", default=list(range(0, 5000, 1000)),
                        help="正式预测用的种子偏移量，默认复用前五组")
    parser.add_argument("--cv-seeds", type=int, default=1, help="历史验证用前几组种子，默认一组")
    args = parser.parse_args()
    if not 4 <= args.folds <= 8 or not 1 <= args.cv_seeds <= len(args.offsets):
        parser.error("窗口数量须为四至八，验证种子数须在一和正式种子数之间。")
    if len(set(args.offsets)) != len(args.offsets) or min(args.offsets) < 0:
        parser.error("种子偏移量须为互不重复的非负整数。")
    with tempfile.TemporaryDirectory() as temp:
        config = prepare(Path(temp))
        sys.path.insert(0, temp)
        try:
            run(config, args)
        finally:
            sys.path.pop(0)
