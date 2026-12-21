"""复用 rouaanaim 的 Store Sales - Neural Demand Forecasts，按种子重新训练并融合。"""
import argparse
import ast
import gc
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "参考" / "store-sales-neural-demand-forecasts.ipynb"
VERSION = "ed2d822f8fd71088dc4ca56b898c5c3d0c98204a332f9f02e9e3ea15f4d794bb"
DATA = ROOT / "data" / "store-sales-time-series-forecasting"
OUTPUT = ROOT / "outputs-refit"

# 左侧保留历史缓存键。前两项共用网络结构，第二项额外匹配促销强度。
MODEL_NAMES = {
    "hurdle": "基础销量发生网络",
    "hurdle_matched": "促销匹配销量发生网络",
    "direct": "品类直接回归网络",
    "store": "门店上下文网络",
    "factor": "季节因子网络",
    "adaptive_calendar": "日历残差网络",
    "graph": "品类检索图网络",
}


def prepare(directory):
    """只加载核对过的参考版本中的模型模块和固定权重。"""
    raw = NOTEBOOK.read_bytes()
    if hashlib.sha256(raw).hexdigest() != VERSION:
        raise ValueError("参考笔记本版本发生变化，请先核对模型源码和权重。")
    cells = ["".join(cell["source"]) for cell in json.loads(raw)["cells"]]
    for cell in cells[3:15]:
        header, code = cell.split("\n", 1)
        name = header.removeprefix("%%writefile ").strip()
        if Path(name).name != name or not name.endswith(".py"):
            raise ValueError("参考模型文件名无效。")
        (directory / name).write_text(code, encoding="utf-8")
    constants = {}
    for node in ast.parse(cells[25]).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("families", "models"):
                constants[name] = ast.literal_eval(node.value)
            if name == "weights":
                constants[name] = np.asarray(ast.literal_eval(node.value.args[0]))
    return constants


def cached(path, fit, shape):
    if path.exists():
        prediction = np.load(path, allow_pickle=False)
    else:
        key, seed_offset = path.stem.rsplit("_", 1)
        print(f"正在训练{MODEL_NAMES.get(key, key)}，种子偏移 {seed_offset}", flush=True)
        prediction = np.asarray(fit(), dtype=np.float64)
        gc.collect()
    if prediction.shape != shape or not np.isfinite(prediction).all() or prediction.min() < 0:
        raise ValueError(f"{path.name} 预测异常，请检查数据或模型。")
    if not path.exists():
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, prediction)
        tmp.replace(path)
    return prediction


def cache_root(panel, config, source_hash=None):
    weights = config["weights"]
    if panel.families.tolist() != config["families"] or weights.shape != (len(panel.families), 7):
        raise ValueError("品类顺序或模型权重维度不匹配。")
    if (weights < 0).any() or not np.allclose(weights.sum(1), 1):
        raise ValueError("品类权重必须非负且各行之和为 1。")
    digest = hashlib.sha256(NOTEBOOK.read_bytes()) if source_hash is None else source_hash.copy()
    for file in sorted(DATA.glob("*.csv")):
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    cache = OUTPUT / digest.hexdigest()[:16]
    return cache


def predictions(panel, config, offsets, cache, *, prepared=None):
    """逐轮返回七个模型的累计平均对数销量与营业概率。"""
    from deep_schedule import neural_schedule
    from deep_panel_open import predict_open_probability
    from deep_direct import predict_direct
    from deep_store import predict_store
    from deep_panel_hurdle import predict_hurdle
    from deep_panel import predict_panel
    from deep_calendar_adaptive import predict_adaptive
    from deep_retrieval_family import predict_family_graph

    cutoff = panel.test_start
    cache.mkdir(parents=True, exist_ok=True)
    if prepared is None:
        active = predict_open_probability(panel, cutoff, run_lengths=True)
        adjusted, jobs = neural_schedule(panel, DATA, cutoff)
    else:
        # 允许独立控制营业概率和促销排期，避免重复修复已处理的输入。
        active, adjusted, jobs = prepared
    print("排期修复日期与门店数", [(j["date"], len(j["stores"])) for j in jobs], flush=True)
    args = (adjusted, DATA, cutoff)
    shape = (panel.horizon, len(panel.stores), len(panel.families))
    totals = np.zeros((*shape, len(config["models"])))
    for count, offset in enumerate(offsets, 1):
        # 偏移为零时完全沿用原模型参数，其他轮次仅改变网络及抽样种子。
        models = {
            "hurdle": lambda: predict_hurdle(*args, seed=411 + offset, adjust_schedule=False),
            "hurdle_matched": lambda: predict_hurdle(
                *args, seed=892 + offset, steps=3900, matched=True, adjust_schedule=False),
            "direct": lambda: predict_direct(*args, seed=271 + offset, device="cpu"),
            "store": lambda: predict_store(*args, seed=715 + offset),
            "factor": lambda: predict_panel(*args, seed=161 + offset, adjust_schedule=False)[0],
            "adaptive_calendar": lambda: predict_adaptive(*args, seed=919 + offset),
            "graph": lambda: predict_family_graph(
                *args, seed=721 + offset, steps=4000, samples=52000, adaptive=True),
        }
        for j, name in enumerate(config["models"]):
            raw = cached(cache / f"{name}_{offset}.npy", models[name], (shape[0], shape[1] * shape[2]))
            totals[..., j] += np.log1p(raw).reshape(shape)
        yield totals / count, active


def train(config, offsets):
    from forecast import load_panel, write_submission

    torch.set_num_threads(2)
    panel = load_panel(DATA)
    cache = cache_root(panel, config)
    for count, (logs, active) in enumerate(predictions(panel, config, offsets, cache), 1):
        combined = (logs * config["weights"]).sum(axis=-1)
        expected = np.expm1(combined * active[:, :, None]).reshape(panel.horizon, -1)
        path = OUTPUT / ("seeds_" + "_".join(map(str, offsets[:count]))) / "submission.csv"
        tmp = path.with_suffix(".tmp")
        write_submission(panel, expected, tmp)
        tmp.replace(path)
        print(f"已生成 {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offsets", nargs="+", type=int, default=[0, 1000],
                        help="每组分别在网络初始种子上加此偏移量，默认运行 0 和 1000 两组")
    offsets = parser.parse_args().offsets
    if len(set(offsets)) != len(offsets) or min(offsets) < 0:
        parser.error("种子偏移量须为互不重复的非负整数。")
    with tempfile.TemporaryDirectory() as temp:
        config = prepare(Path(temp))
        sys.path.insert(0, temp)
        try:
            train(config, offsets)
        finally:
            sys.path.pop(0)
