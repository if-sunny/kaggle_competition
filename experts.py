"""用历史相似日和跨店趋势修正七网络的预测，不读取外部预测文件。"""
import numpy as np


def signals(panel, baseline):
    # baseline 为日期、门店、品类排列的对数预测。
    h, s, f = baseline.shape
    cut = panel.test_start
    y = panel.sales[:cut].reshape(-1, s, f)
    promo = np.log1p(panel.promos[:cut+h].reshape(-1, s, f).astype(float))
    opened = np.nansum(y, axis=2) > 0
    logs = np.log1p(np.nan_to_num(y)).astype(float)
    sparse = ((logs[-56:] > 0).sum(0) < 0.4 * opened[-56:].sum(0)[:, None])
    diffs, groups = [], []
    for lead in range(h):
        idx = cut + lead % 7 - 7 * np.arange(1, 13)
        valid = opened[idx, :, None]
        hist = logs[idx]
        target = promo[cut + lead]
        # 专家一：近期且促销强度相似的同星期营业日获得更大权重。
        distance = np.abs(promo[idx] - target)
        weight = valid * np.exp(-0.15 * np.arange(12)[:, None, None] - 1.4 * distance)
        base = baseline[lead]
        local = ((weight * hist).sum(0) + 2 * base) / (weight.sum(0) + 2)
        # 专家二：估计同品类在其他门店的近期变化，剔除本店以免重复计入。
        def average(a, b):
            count = valid[a:b].sum(0)
            return (hist[a:b] * valid[a:b]).sum(0) / np.maximum(count, 1), count

        recent, nr = average(0, 3)
        older, no = average(3, 12)
        good = (nr >= 2) & (no >= 5)
        trend = np.clip(recent - older, -0.5, 0.5) * good
        peers = (trend.sum(0) - trend) / (good.sum(0) - good + 5)
        pooled = np.where(good, np.maximum(older + peers, 0), base)
        # 对疑似停业和极端差异保守修正，避免把接近零的预测大幅抬高。
        delta = np.stack([local - base, pooled - base], axis=-1)
        diffs.append(np.clip(delta, -0.6, 0.6) * np.minimum(base[..., None], 1))
        unusual = np.abs(target - np.median(promo[idx], axis=0)) > 0.5
        groups.append(4 * int(lead >= h // 2) + 2 * sparse + unusual)
    return np.stack(diffs), np.stack(groups)


def learn(samples, residuals):
    """学习分组残差系数，向零收缩且两个专家合计最多修正四成。"""
    x = np.concatenate([d.reshape(-1, 2) for d, _ in samples])
    group = np.concatenate([g.ravel() for _, g in samples])
    y = np.asarray(residuals).ravel()
    weights = np.zeros((8, 2))
    for k in range(8):
        mask = group == k
        z = x[mask]
        a = z.T @ z + (20 + 0.005 * len(z)) * np.eye(2)
        b = z.T @ y[mask]
        # 二次函数在三角形内的最小值位于驻点或三条边之一。
        points = [np.linalg.solve(a, b)]
        corners = np.array([[0., 0.], [0.4, 0.], [0., 0.4]])
        for p, q in zip(corners, np.roll(corners, 1, axis=0)):
            v = q - p
            points.append(p + v * np.clip(v @ (b - a @ p) / (v @ a @ v), 0, 1))
        weights[k] = min((w for w in points if w.min() >= -1e-12 and w.sum() <= 0.400001),
                         key=lambda w: w @ a @ w - 2 * w @ b)
    return weights


def correct(base, sample, weights):
    delta, group = sample
    return np.maximum(0, base + (delta * weights[group]).sum(-1))
