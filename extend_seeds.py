"""复用已有预测，在 outputs-twenty 下分别保存 10、15 和 20 组种子的结果。"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neural_refit import prepare, predictions, cache_root, DATA, ROOT


def run(config):
    from forecast import load_panel, write_submission

    torch.set_num_threads(2)
    panel = load_panel(DATA)
    cache = cache_root(panel, config)
    out = ROOT / "outputs-twenty"
    out.mkdir(exist_ok=True)
    offsets = list(range(0, 20000, 1000))
    for n, (logs, active) in enumerate(predictions(panel, config, offsets, cache), 1):
        print(f"已完成 {n}/20 组", flush=True)
        if n not in (10, 15, 20):
            continue
        values = np.expm1((logs * config["weights"]).sum(-1) * active[:, :, None])
        tmp = out / "pending.tmp"
        write_submission(panel, values.reshape(panel.horizon, -1), tmp)
        if n == 10:
            old = ROOT / "outputs-upgrade" / cache.name / "c874ee258e" / "原结构_10组种子.csv"
            if old.exists():
                a, b = [pd.read_csv(p).set_index("id").sales.sort_index() for p in (old, tmp)]
                if not a.index.equals(b.index) or not np.allclose(a, b, atol=1e-6, rtol=1e-6):
                    raise ValueError("十组预测与历史基线不一致，请核对缓存和排期修复。")
                print("十组基线复核通过", flush=True)
        path = out / f"submission_{n}.csv"
        tmp.replace(path)
        print("已保存", path, flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        config = prepare(Path(folder))
        sys.path.insert(0, folder)
        run(config)
