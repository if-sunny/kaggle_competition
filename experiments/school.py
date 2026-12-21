"""学习及办公用品专项实验。保留十组基线的其余品类，按日期滚动验证。"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_models"))
from forecast import load_panel
from deep_panel_open import predict_open_probability
from neural_refit import DATA, cache_root
from experiments.adaptive import historical_panel

FAMILY = "SCHOOL AND OFFICE SUPPLIES"
OUT = ROOT / "outputs-school"


def features(panel, origin, family, regions):
    """每个起点同时生成未来十六天特征，所有销售统计严格止于起点前。"""
    ns = len(panel.stores)
    y = np.log1p(panel.sales.reshape(len(panel.dates), ns, -1)[:, :, family])
    promo = panel.promos.reshape(len(panel.dates), ns, -1)[:, :, family]
    days = np.arange(origin, origin + 16)
    dates = pd.DatetimeIndex(panel.dates[days])
    values = [np.tile(panel.stores, 16), np.tile(regions, 16)]
    for v in (np.arange(16), dates.dayofweek, dates.month, dates.day, dates.dayofyear):
        values.append(np.repeat(v, ns))
    planned = np.log1p(promo[days])
    values.append(planned.ravel())
    for length in (7, 28, 84):
        past = y[origin-length:origin]
        for stat in (np.nanmean(past, 0), np.nanstd(past, 0), (past > 0).mean(0)):
            values.append(np.tile(stat, 16))
    same = origin + np.arange(16)[:, None] % 7 - 7 * np.arange(1, 9)
    values.append(np.nanmean(y[same], 1).ravel())
    # 去年同期相对去年前四周的变化，分别在本店和所在省份估计。
    previous = y[days - 364]
    change = previous - np.nanmean(y[origin-392:origin-364], 0)
    regional = pd.DataFrame(change.T).groupby(regions).transform("mean").to_numpy().T
    values.extend([previous.ravel(), change.ravel(), regional.ravel()])
    return np.column_stack(values)


def specialist(panel, family, regions, cutoff):
    ns = len(panel.stores)
    y = np.log1p(panel.sales.reshape(len(panel.dates), ns, -1)[:, :, family])
    origins = range(cutoff - 16, 392, -8)
    x = np.vstack([features(panel, t, family, regions) for t in origins])
    target = np.concatenate([y[t:t+16].ravel() for t in origins])
    valid = np.isfinite(target)
    model = CatBoostRegressor(iterations=350, depth=6, learning_rate=0.055,
                              loss_function="RMSE", random_seed=2026, thread_count=3,
                              verbose=False, allow_writing_files=False)
    model.fit(x[valid], target[valid])
    return np.maximum(0, model.predict(features(panel, cutoff, family, regions))).reshape(16, ns)


def raw(cache, config, family, offset):
    logs = [np.log1p(np.load(cache / f"{name}_{offset}.npy")[:, family::33])
            for name in config["models"]]
    return np.stack(logs, -1) @ config["weights"][family]


def main():
    OUT.mkdir(exist_ok=True)
    panel = load_panel(DATA)
    config = json.loads((ROOT / "reference_models/config.json").read_text(encoding="utf-8"))
    config["weights"] = np.asarray(config["weights"])
    cache = cache_root(panel, config)
    family = config["families"].index(FAMILY)
    stores = pd.read_csv(DATA / "stores.csv").set_index("store_nbr").loc[panel.stores]
    regions = pd.factorize(stores.state)[0]
    rows = []
    for fold in (4, 3, 2, 1):
        cut = panel.test_start - fold * 16
        masked, truth = historical_panel(panel, cut)
        active = predict_open_probability(masked, cut, run_lengths=True)
        base = raw(cache / "history" / str(panel.dates[cut]), config, family, 0) * active
        tree = specialist(masked, family, regions, cut)
        row = dict(start=str(panel.dates[cut]))
        for share in (0, 5, 10, 20, 100):
            err = base + share / 100 * (tree - base) - truth[:, :, family]
            row[f"tree_{share}"] = np.sqrt(np.mean(err**2))
        rows.append(row)
        print(row, flush=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "validation.csv", index=False)
    # 前两窗选权重，后两窗必须分别胜过基线。
    key = min(["tree_0", "tree_5", "tree_10", "tree_20"],
              key=lambda k: (scores[k][:2]**2).mean())
    passed = (scores[key].iloc[2:] < scores.tree_0.iloc[2:] - 1e-6).all()
    base_file = ROOT / "outputs-twenty/submission_10.csv"
    submission = pd.read_csv(base_file, float_precision="round_trip").set_index("id")
    test = pd.read_csv(DATA / "test.csv")
    ids = test[test.family == FAMILY].sort_values(["date", "store_nbr"]).id
    baseline = np.log1p(submission.loc[ids, "sales"].to_numpy()).reshape(16, -1)
    draws = np.stack([raw(cache, config, family, seed * 1000) for seed in range(20)])
    active = predict_open_probability(panel, panel.test_start, run_lengths=True)
    draws *= active
    if not np.allclose(draws[:10].mean(0), baseline, atol=1e-6):
        raise ValueError("前十组预测未能复现基线，请检查缓存与数据版本。")
    trimmed = np.sort(draws, 0)[2:-2].mean(0)
    median = np.median(draws, 0)
    spread = draws.std(0)
    scale = np.median(spread)
    strength = 0.35 * spread / (spread + scale + 1e-8)
    robust = baseline + strength * ((trimmed + median) / 2 - baseline)
    tree = specialist(panel, family, regions, panel.test_start)
    plans = {"robust": robust, "trimmed": trimmed, "median": (baseline + median)/2,
             "tree": baseline + (int(key.split("_")[1]) or 5) / 100 * (tree - baseline)}
    for name, pred in plans.items():
        result = submission.copy()
        result.loc[ids, "sales"] = np.expm1(pred.ravel())
        if not np.isfinite(result.sales).all() or result.sales.min() < 0:
            raise ValueError("销量预测含无效值。")
        result.to_csv(OUT / f"submission_{name}.csv")
    print("专项树模型通过验证" if passed else "专项树模型未通过验证，暂不推荐提交", key)
    print("稳健融合仅有测试期多种子缓存，尚未通过多种子历史验证。")


if __name__ == "__main__":
    main()
