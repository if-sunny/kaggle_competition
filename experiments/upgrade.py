"""用相同种子比较七网络原结构与门控增强结构。"""
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from neural_refit import ROOT, DATA, cache_root, predictions, prepare


class BasketResidual(nn.Module):
    """以同店其他品类的平均隐状态为上下文，调节各品类残差。"""
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.norm = nn.LayerNorm(48)
        self.message = nn.Sequential(nn.Linear(48, 16), nn.SiLU(), nn.Linear(16, 48))
        self.gate = nn.Linear(48, 48)
        nn.init.zeros_(self.message[-1].weight)
        nn.init.zeros_(self.message[-1].bias)

    def forward(self, x):
        z = self.norm(x)
        peers = (z.sum(1, keepdim=True) - z) / max(1, x.size(1) - 1)
        return self.layer(x) + self.gate(z).sigmoid() * self.message(peers)


class DynamicBlock(nn.Module):
    """为直接回归分支增加逐样本的低秩通道门控，初始缩放为一。"""
    def __init__(self, block, width):
        super().__init__()
        self.block = block
        self.gate = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 16),
                                  nn.SiLU(), nn.Linear(16, width))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x):
        return self.block(x) * (1 + 0.5 * self.gate(x).tanh())


def enhance():
    import deep_direct
    import deep_panel_hurdle

    class EnhancedHurdle(deep_panel_hurdle.HurdleNet):
        def __init__(self, hist, nfeat, ncal):
            super().__init__(hist, nfeat, ncal)
            self.layer = BasketResidual(self.layer)

    class EnhancedDirect(deep_direct.FamilyConditionedMLP):
        def __init__(self, numeric_width, n_stores, n_families, width=128):
            super().__init__(numeric_width, n_stores, n_families, width)
            self.blocks = nn.ModuleList(DynamicBlock(b, width) for b in self.blocks)

    deep_panel_hurdle.HurdleNet = EnhancedHurdle
    deep_direct.FamilyConditionedMLP = EnhancedDirect


def run(config):
    from forecast import load_panel, write_submission

    torch.set_num_threads(2)
    panel = load_panel(DATA)
    original = cache_root(panel, config)
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]
    out = ROOT / "outputs-upgrade" / original.name / version
    enhanced = out / "cache"
    enhanced.mkdir(parents=True, exist_ok=True)
    offsets = list(range(0, 10000, 1000))
    for label, cache in [("原结构", original), ("门控增强", enhanced)]:
        print("开始", label, flush=True)
        if cache == enhanced:
            enhance()
            # 仅复用结构未变的四个网络，其他三个从头训练。
            for name in ("store", "factor", "adaptive_calendar", "graph"):
                for offset in offsets:
                    src = original / f"{name}_{offset}.npy"
                    tmp = enhanced / f"{name}_{offset}.tmp"
                    shutil.copyfile(src, tmp)
                    tmp.replace(enhanced / src.name)
        for count, (logs, active) in enumerate(predictions(panel, config, offsets, cache), 1):
            print(f"{label}已完成 {count}/10 组种子", flush=True)
            if count not in (5, 10):
                continue
            avg = (logs * config["weights"]).sum(-1)
            pred = np.expm1(avg * active[:, :, None]).reshape(panel.horizon, -1)
            path = out / f"{label}_{count}组种子.csv"
            write_submission(panel, pred, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            print("已保存", path, flush=True)
    print("全部完成", out, flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        config = prepare(Path(folder))
        sys.path.insert(0, folder)
        run(config)
