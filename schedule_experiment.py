"""固定十组销量种子，独立检验促销排期和营业概率的五种子融合。"""
import hashlib
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neural_refit import DATA, ROOT, cache_root, cached, predictions, prepare


def save(panel, folder, name, conditional, probability):
    from forecast import write_submission

    values = np.expm1(conditional * probability[:, :, None]).reshape(panel.horizon, -1)
    path = folder / f"submission_{name}.csv"
    tmp = path.with_suffix(".tmp")
    write_submission(panel, values, tmp)
    frame = pd.read_csv(tmp)
    if not np.array_equal(frame.id, panel.sample_ids) or not frame.id.is_unique:
        raise ValueError("提交文件编号错误，请检查测试集。")
    tmp.replace(path)
    print("已保存", path, flush=True)


def run(config):
    from forecast import load_panel
    from deep_schedule import HistoricalSchedules, neural_schedule
    from deep_panel_open import predict_open_probability

    torch.set_num_threads(2)
    panel = load_panel(DATA)
    cut = panel.test_start
    cache = cache_root(panel, config)
    folder = ROOT / "outputs-schedule" / cache.name
    folder.mkdir(parents=True, exist_ok=True)
    shape = (panel.horizon, len(panel.stores), len(panel.families))
    offsets = list(range(0, 10000, 1000))
    # 复用十组原始网络输出，不改写任何基线缓存。
    conditional = np.zeros(shape)
    for offset in offsets:
        for j, name in enumerate(config["models"]):
            path = cache / f"{name}_{offset}.npy"
            if not path.exists():
                raise FileNotFoundError(f"缺少基线缓存 {path}，请先运行十组种子训练。")
            raw = np.load(path, allow_pickle=False).reshape(shape)
            conditional += np.log1p(raw) * config["weights"][:, j] / len(offsets)

    def opening(seed):
        return cached(folder / f"open_{seed}.npy",
                      lambda: predict_open_probability(panel, cut, seed=seed, run_lengths=True),
                      shape[:2])

    original = opening(2026)
    expected = np.expm1(conditional * original[:, :, None]).reshape(panel.horizon, -1)
    group = "seeds_" + "_".join(map(str, offsets))
    baseline = cache.parent / group / "submission.csv"
    if not baseline.exists():
        baseline = ROOT / "outputs-twenty/submission_10.csv"
    if not baseline.exists():
        raise FileNotFoundError("请先按 README 中的十组种子命令生成基线文件。")
    actual = pd.read_csv(baseline).set_index("id")
    if not np.allclose(expected[panel.test_days, panel.test_series],
                       actual.loc[panel.test_ids, "sales"], rtol=1e-6, atol=1e-6):
        raise ValueError("十组预测未复现基线，停止实验。")
    print("十组基线复核通过，开始融合营业概率", flush=True)
    # 营业模型始终读取原始促销信号，保留可能反映停业的排期空白。
    averaged = np.mean([opening(2026 + i) for i in offsets[:5]], axis=0)
    if not np.all(averaged <= 1):
        raise ValueError("营业概率超出范围。")
    save(panel, folder, "open5", conditional, averaged)

    hist = HistoricalSchedules(panel, DATA, cut)
    repaired = []
    for offset in offsets[:5]:
        seed = 923 + offset
        print("训练促销修复网络，种子", seed, flush=True)
        adjusted, jobs = neural_schedule(panel, DATA, cut, model=hist.train(seed=seed))
        repaired.append(adjusted.promos[cut:].astype(float))
    # 在对数空间融合后取最近整数，未被识别为异常的排期保持原值。
    counts = panel.promos.copy()
    counts[cut:] = np.rint(np.expm1(np.mean(np.log1p(repaired), axis=0)))
    changes = np.count_nonzero(counts[cut:] != repaired[0])
    print("相对单种子修复变化的排期数", changes, flush=True)
    if not changes:
        print("促销排期未改变，只需测试营业概率版本。", flush=True)
        return
    adjusted = replace(panel, promos=counts)
    digest = hashlib.sha256(counts[cut:].tobytes()).hexdigest()[:16]
    new_cache = folder / "cache" / digest
    np.save(folder / "promotions.npy", counts[cut:])
    # 促销变化会影响跨日期和跨门店特征，重新计算全部七个销量分支。
    stream = predictions(panel, config, offsets, new_cache, prepared=(original, adjusted, jobs))
    for n, (logs, _) in enumerate(stream, 1):
        print(f"新排期销量训练已完成 {n}/10 组", flush=True)
    updated = (logs * config["weights"]).sum(axis=-1)
    save(panel, folder, "promo5", updated, original)
    save(panel, folder, "both5", updated, averaged)
    print("三个实验全部完成", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        config = prepare(Path(temp))
        sys.path.insert(0, temp)
        run(config)
