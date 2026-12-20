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
        print(f"正在训练 {path.stem}", flush=True)
        prediction = np.asarray(fit(), dtype=np.float64)
        gc.collect()
    if prediction.shape != shape or not np.isfinite(prediction).all() or prediction.min() < 0:
        raise ValueError(f"{path.name} 预测异常，请检查数据或模型。")
    if not path.exists():
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, prediction)
        tmp.replace(path)
    return prediction


def train(config, offsets):
    from forecast import load_panel, write_submission
    from deep_schedule import neural_schedule
    from deep_panel_open import predict_open_probability
    from deep_direct import predict_direct
    from deep_store import predict_store
    from deep_panel_hurdle import predict_hurdle
    from deep_panel import predict_panel
    from deep_calendar_adaptive import predict_adaptive
    from deep_retrieval_family import predict_family_graph

    torch.set_num_threads(2)
    panel = load_panel(DATA)
    cutoff = panel.test_start
    weights = config["weights"]
    if panel.families.tolist() != config["families"] or weights.shape != (len(panel.families), 7):
        raise ValueError("品类顺序或模型权重维度不匹配。")
    if (weights < 0).any() or not np.allclose(weights.sum(1), 1):
        raise ValueError("品类权重必须非负且各行之和为 1。")
    digest = hashlib.sha256(NOTEBOOK.read_bytes())
    for file in sorted(DATA.glob("*.csv")):
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    cache = OUTPUT / digest.hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    active = predict_open_probability(panel, cutoff, run_lengths=True)
    adjusted, jobs = neural_schedule(panel, DATA, cutoff)
    print("排期修复日期与门店数", [(j["date"], len(j["stores"])) for j in jobs], flush=True)
    args = (adjusted, DATA, cutoff)
    shape = (panel.horizon, len(panel.stores), len(panel.families))
    combined = np.zeros(shape)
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
            combined += np.log1p(raw).reshape(shape) * weights[:, j]
        # 每个网络先在对数空间平均，再对营业概率进行一次修正。
        expected = np.expm1(combined / count * active[:, :, None]).reshape(shape[0], -1)
        path = OUTPUT / ("seeds_" + "_".join(map(str, offsets[:count]))) / "submission.csv"
        tmp = path.with_suffix(".tmp")
        write_submission(panel, expected, tmp)
        tmp.replace(path)
        print(f"已生成 {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offsets", nargs="+", type=int, default=[0, 1000], help="依次累加的随机种子偏移量")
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
