"""独立九网络实验，沿用 seven.py 缓存，比较时间卷积和门店图传播。"""
import argparse
import hashlib
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from . import seven
from experiments.seven import ROOT, DATA, MODELS, prepare
from experiments.experts import signals, learn, correct


def adjacency(stores, ids):
    # 只用门店静态属性建图，避免训练样本看到未来销量。
    meta = stores.set_index("store_nbr").loc[ids]
    a = np.zeros((len(ids), len(ids)), dtype=np.float32)
    for col, strength in [("city", 3), ("state", 1), ("type", 1), ("cluster", 3)]:
        x = meta[col].to_numpy()
        a += strength * (x[:, None] == x)
    np.fill_diagonal(a, 0)
    return torch.from_numpy(a / np.maximum(a.sum(1, keepdims=True), 1))


class TemporalConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Conv1d(3 if i == 0 else 12, 12, 3, dilation=2**i)
                                    for i in range(6))

    def forward(self, seq):
        # 只在左侧填充；最后位置的感受野覆盖完整的 84 日历史。
        for layer in self.layers:
            y = F.silu(layer(F.pad(seq, (2 * layer.dilation[0], 0))))
            seq = y if seq.size(1) == 3 else seq + y
        return seq[:, :, -1]


class GraphDemandNet(nn.Module):
    def __init__(self, adj):
        super().__init__()
        self.register_buffer("adj", adj)
        self.self_layer = nn.Linear(32, 32)
        self.peer_layer = nn.Linear(32, 32)

    def forward(self, z):
        # 每个样本是一组同日同品类的所有门店，沿门店维度传播消息。
        nodes = z.reshape(-1, len(self.adj), 32)
        pooled = self.adj @ nodes
        return (nodes + F.silu(self.self_layer(nodes) + self.peer_layer(pooled))).reshape(-1, 32)


class Predictor(nn.Module):
    def __init__(self, hist, stores, graph):
        super().__init__()
        self.store = nn.Embedding(len(hist.stores), 10)
        self.family = nn.Embedding(len(hist.families), 10)
        self.encoder = GraphDemandNet(adjacency(stores, hist.stores)) if graph else TemporalConvNet()
        self.fc = nn.Linear(hist.calendar.shape[-1] + 28 + (0 if graph else 12), 32)
        self.head = nn.Sequential(nn.SiLU(), nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 2))

    def forward(self, features, store, family, seq):
        parts = [features, self.store(store), self.family(family)]
        if seq is not None:
            parts.append(self.encoder(seq))
        z = self.fc(torch.cat(parts, dim=1))
        if seq is None:
            z = self.encoder(z)
        opening, change = self.head(z).unbind(1)
        return opening, opening.sigmoid() * F.softplus(features[:, 0] + change, beta=4)


def fit(hist, stores, args, graph, device):
    seed = args.seed + 7 + int(graph)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Predictor(hist, stores, graph).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.extra_steps, eta_min=0.0001)
    ns, nf = len(hist.stores), len(hist.families)
    cut = hist.cutoff

    def batch(t, s, f, origin):
        # 只读预测起点之前的真实销量，目标日促销排期已知。
        lead = t - origin
        idx = origin[:, None] + (lead % 7)[:, None] - np.arange(1, 9) * 7
        opened = hist.opened[idx, s[:, None]]
        values = hist.logs[idx, s[:, None], f[:, None]]
        promo = hist.promo[t, s, f]
        distance = np.abs(hist.promo[idx, s[:, None], f[:, None]] - promo[:, None])
        w = opened * np.exp(-distance)
        base = (w * values).sum(1) / np.maximum(w.sum(1), 1e-5)
        features = np.column_stack([base, values.mean(1), values.std(1), opened.mean(1),
                                    promo, hist.peer[t, f], hist.active[t, s], lead / 15,
                                    hist.calendar[t, s]])
        seq = None
        if not graph:
            past = origin[:, None] - np.arange(84, 0, -1)
            raw = np.stack([hist.logs[past, s[:, None], f[:, None]],
                            hist.promo[past, s[:, None], f[:, None]],
                            hist.opened[past, s[:, None]]], axis=1)
            seq = torch.as_tensor(raw, dtype=torch.float32, device=device)
        return net(torch.as_tensor(features, dtype=torch.float32, device=device),
                   torch.as_tensor(s, dtype=torch.long, device=device),
                   torch.as_tensor(f, dtype=torch.long, device=device), seq)

    for step in range(args.extra_steps):
        n = 8 if graph else 128
        t = rng.integers(max(99, cut - args.days), cut, n)
        f = rng.integers(0, nf, n)
        origin = t - rng.integers(0, 16, n)
        if graph:
            t, f, origin = (np.repeat(v, ns) for v in (t, f, origin))
            s = np.tile(np.arange(ns), n)
        else:
            s = rng.integers(0, ns, n)
        logits, pred = batch(t, s, f, origin)
        target = torch.as_tensor(hist.logs[t, s, f], device=device)
        active = torch.as_tensor(hist.opened[t, s], dtype=torch.float32, device=device)
        mask = torch.as_tensor(hist.valid[t, s], dtype=torch.float32, device=device)
        loss = (pred - target).square() + 0.3 * F.binary_cross_entropy_with_logits(logits, active, reduction="none")
        opt.zero_grad(set_to_none=True)
        ((loss * mask).sum() / mask.sum().clamp_min(1)).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        schedule.step()
        if (step + 1) % 500 == 0:
            print("训练步数", step + 1, flush=True)
    net.eval()
    with torch.no_grad():
        t, f, s = np.indices((16, nf, ns)).reshape(3, -1)
        results = []
        for i in range(0, len(t), 8 * ns):
            sl = slice(i, i + 8 * ns)
            results.append(batch(t[sl] + cut, s[sl], f[sl], np.full_like(t[sl], cut))[1].cpu().numpy())
        return np.concatenate(results).reshape(16, nf, ns).transpose(0, 2, 1)


def run(args):
    torch.set_num_threads(2)
    digest = hashlib.sha256()
    for path in [ROOT / "experiments" / "seven.py", ROOT / "experiments" / "demand.py", ROOT / "experiments" / "experts.py", *sorted(DATA.glob("*.csv"))]:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    cache = ROOT / "outputs-seven" / f"{digest.hexdigest()[:10]}_{args.days}_{args.steps}_{args.seed}"
    train, test, holidays = [pd.read_csv(DATA / name, parse_dates=["date"])
                             for name in ("train.csv", "test.csv", "holidays_events.csv")]
    stores = pd.read_csv(DATA / "stores.csv")
    dates = [test.date.min() - pd.Timedelta(days=16*i) for i in range(args.folds, -1, -1)]
    if not all((cache / f"{d.date()}_{m.__name__}.npy").exists() for d in dates for m in MODELS):
        print("先补齐七网络缺少的预测", flush=True)
        seven.run(args)
    digest.update((ROOT / "experiments" / "nine.py").read_bytes())
    out = ROOT / "outputs-nine" / cache.name / f"{digest.hexdigest()[:8]}_{args.extra_steps}"
    report = out / f"folds_{args.folds}"
    report.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scores, history = [], {}
    for start in dates:
        final = start == dates[-1]
        future = test if final else train.loc[(train.date >= start) & (train.date < start + pd.Timedelta(days=16))]
        hist, ordered = prepare(train, future, stores, holidays, args.days)
        base = np.mean([np.load(cache / f"{start.date()}_{m.__name__}.npy") for m in MODELS], axis=0)
        models = {}
        for name in ("TCN", "GNN"):
            path = out / f"{start.date()}_{name}.npy"
            print(start.date(), name, "读取缓存" if path.exists() else "开始训练", flush=True)
            v = np.load(path) if path.exists() else fit(hist, stores, args, name == "GNN", device)
            if v.shape != base.shape or not np.isfinite(v).all() or v.min() < 0:
                raise ValueError(f"{name} 预测异常，请检查缓存或训练过程。")
            if not path.exists():
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp, v)
                tmp.replace(path)
            models[name] = v
        combos = {"seven": base, "eight_tcn": (7*base + models["TCN"])/8,
                  "eight_gnn": (7*base + models["GNN"])/8, "nine": (7*base + sum(models.values()))/9}
        panel = SimpleNamespace(test_start=hist.cutoff, sales=np.expm1(hist.logs), promos=np.expm1(hist.promo))
        if not final:
            truth = np.log1p(ordered.sales.to_numpy()).reshape(base.shape)
        for name, pred in combos.items():
            samples, errors = history.setdefault(name, ([], []))
            sig = signals(panel, pred)
            models[name] = pred
            if samples:
                models[name + "_corrected"] = correct(pred, sig, learn(samples, errors))
            if not final:
                samples.append(sig)
                errors.append(truth - pred)
        if not final:
            scores.append({key: np.sqrt(np.mean((v - truth)**2)) for key, v in models.items()})
            pd.DataFrame(scores, index=dates[:len(scores)]).to_csv(report / "validation.csv", index_label="start")
            continue
        baseline = "seven_corrected" if all(r["seven_corrected"] < r["seven"] - 1e-6 for r in scores[-2:]) else "seven"
        candidates = [k for k in models if k.startswith(("eight", "nine"))
                      and all(r[k] < r[baseline] - 1e-6 for r in scores[-2:])]
        best = min(candidates, key=lambda k: sum(r[k]**2 for r in scores[-2:]), default=baseline)
        sample = pd.read_csv(DATA / "sample_submission.csv")
        for key in ("nine", best):
            sample["sales"] = sample.id.map(pd.Series(np.expm1(models[key].ravel()), index=ordered.id))
            if len(sample) != len(test) or not np.isfinite(sample.sales).all() or sample.sales.min() < 0:
                raise ValueError("提交文件编号或销量异常。")
            sample.to_csv(report / f"submission_{key}.csv", index=False)
        sample.to_csv(report / "submission.csv", index=False)
        print("推荐方案", best, report / "submission.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=4200, help="原七网络训练步数，决定复用哪组缓存")
    parser.add_argument("--extra-steps", type=int, default=4200, help="两个新增网络各自的训练步数")
    parser.add_argument("--days", type=int, default=660)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if not 3 <= args.folds <= 6 or not 84 <= args.days <= 1400 or min(args.steps, args.extra_steps) < 1 or args.seed < 0:
        parser.error("请使用三至六个窗口、84至1400天历史、正训练步数和非负种子。")
    run(args)
