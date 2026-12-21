"""联合预测门店营业、品类有销量的概率和正销量的对数均值。"""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


def calendar_features(dates, stores, holidays):
    """只使用预测时已知的日历信息，按门店所在地匹配节假日。"""
    phase = 2 * np.pi * dates.dayofyear.to_numpy() / 365.25
    day = dates.day.to_numpy()
    common = np.column_stack([
        np.eye(7)[dates.dayofweek], np.sin(phase), np.cos(phase),
        day / 31, (dates.days_in_month - day) / 31,
        (day == 15) | dates.is_month_end, (dates.month == 1) & (day == 1),
    ])
    result = [np.broadcast_to(common[:, None, :], (len(dates), len(stores), common.shape[1]))]
    events = holidays.loc[~holidays.transferred]
    for locale, key in [("National", None), ("Regional", "state"), ("Local", "city")]:
        subset = events[events.locale == locale]
        for types in (["Holiday", "Additional", "Bridge", "Transfer"], ["Event", "Work Day"]):
            selected = subset[subset.type.isin(types)]
            flags = np.zeros((len(dates), len(stores)), dtype=np.float32)
            for j, (_, store) in enumerate(stores.iterrows()):
                local = selected if key is None else selected[selected.locale_name == store[key]]
                flags[:, j] = dates.isin(local.date)
            result.append(flags[:, :, None])
    return np.concatenate(result, axis=2).astype(np.float32)


class History:
    """将历史转换成日期、门店、品类三维数组，按预测起点截断销量。"""

    def __init__(self, rows, dates, cutoff, stores, holidays, raw_promo):
        self.cutoff = cutoff
        self.stores = np.sort(rows.index.get_level_values("store_nbr").unique())
        self.families = np.sort(rows.index.get_level_values("family").unique())
        self.index = pd.MultiIndex.from_product(
            [dates, self.stores, self.families], names=["date", "store_nbr", "family"])
        shape = (len(dates), len(self.stores), len(self.families))
        panel = rows.reindex(self.index)
        if panel.onpromotion.iloc[cutoff * shape[1] * shape[2]:].isna().any():
            raise ValueError("未来 16 天必须包含全部门店和品类的促销记录。")
        raw = panel.sales.to_numpy(np.float32).reshape(shape)[:cutoff]
        self.valid = np.isfinite(raw).all(2)
        self.logs = np.log1p(np.nan_to_num(raw))
        self.opened = (self.logs.sum(2) > 0) & self.valid
        self.promo = np.log1p(panel.onpromotion.fillna(0).to_numpy(np.float32).reshape(shape))
        # 营业预测保留原始排期缺失信号，销量网络可单独使用修复后的排期。
        original = raw_promo.reindex(self.index).fillna(0).to_numpy(np.float32).reshape(shape)
        self.active = original.sum(2) > 0
        self.share = (original > 0).mean(2)
        self.chain = self.active.mean(1)
        self.peer = self.promo.mean(1)
        self.calendar = calendar_features(dates, stores.set_index("store_nbr").loc[self.stores], holidays)

    def features(self, target, store, origin):
        # origin 为预测首日，所有销量索引必须严格早于它。
        lead = target - origin
        if np.any((lead < 0) | (lead >= 16) | (origin < 56) | (origin > self.cutoff)):
            raise ValueError("预测跨度或历史长度无效。")
        same = origin + lead % 7
        promotion = self.promo[target, store]
        local = [promotion, self.peer[target]]
        context = [lead / 15, self.active[target, store], self.share[target, store], self.chain[target]]
        for delta in (-7, -1, 1, 7):
            nearby = np.minimum(target + delta, origin + 15)
            local.append(self.promo[nearby, store] - promotion)
            context.append(self.active[nearby, store])
        for end, width, step in [(origin, 7, 1), (origin, 28, 1), (same, 8, 7)]:
            days = end[:, None] - np.arange(1, width + 1) * step
            opened = self.opened[days, store[:, None]]
            history = self.logs[days, store[:, None]]
            count = opened.sum(1, keepdims=True)
            positive = ((history > 0) & opened[:, :, None]).sum(1)
            amount = (history * opened[:, :, None]).sum(1)
            level = amount / np.maximum(count, 1)
            local.extend([level, positive / np.maximum(count, 1), amount / np.maximum(positive, 1)])
            context.append(count[:, 0] / width)
            if step == 7:
                scheduled = self.promo[days, store[:, None]]
                # 与目标促销强度越接近的历史同星期样本，权重越大。
                weights = np.exp(-np.abs(scheduled - promotion[:, None])) * opened[:, :, None]
                matched = ((history * weights).sum(1) + 2 * level) / (weights.sum(1) + 2)
                local.extend([matched, scheduled.mean(1) - promotion])
        local = np.stack(local, axis=2).astype(np.float32)
        context = np.column_stack([self.calendar[target, store], *context]).astype(np.float32)
        return local, context, store


class DemandNet(nn.Module):
    """同一门店的品类共享客流信息，稀疏品类分别估计成交概率和成交规模。"""

    def __init__(self, stores, families, features, calendar):
        super().__init__()
        self.store = nn.Embedding(stores, 12)
        self.family = nn.Embedding(families, 12)
        self.series = nn.Embedding(stores * families, 6)
        self.register_buffer("ids", torch.arange(families))
        self.open_head = nn.Sequential(nn.Linear(calendar + 12, 48), nn.SiLU(), nn.Linear(48, 1))
        self.shared = nn.Sequential(nn.Linear(calendar + 12 + 2 * families, 64), nn.SiLU(),
                                    nn.Linear(64, 64))
        self.local = nn.Linear(features + 18, 64)
        self.head = nn.Sequential(nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Dropout(0.05),
                                  nn.Linear(64, 2))

    def forward(self, x, calendar, store):
        context = torch.cat([calendar, self.store(store)], dim=1)
        opening = self.open_head(context)
        joint = self.shared(torch.cat([context, x[:, :, 0], x[:, :, 9]], dim=1))
        family = self.family(self.ids).expand(len(store), -1, -1)
        series = self.series(store[:, None] * len(self.ids) + self.ids)
        hidden = self.local(torch.cat([x, family, series], dim=2)) + joint[:, None, :]
        sale, adjustment = self.head(hidden).unbind(2)
        # 以近 28 个自然日的正销量均值为起点，稀疏品类向同星期历史回退。
        base = torch.where(x[:, :, 11] > 0, x[:, :, 11], x[:, :, 14])
        return opening, sale, F.softplus(base + adjustment)


class WindowGate(nn.Module):
    """按日期、门店和品类选择历史窗口，并学习促销等因素带来的偏差。"""

    def __init__(self, stores, families, features, calendar):
        super().__init__()
        self.store = nn.Embedding(stores, 10)
        self.family = nn.Embedding(families, 14)
        self.context = nn.Sequential(nn.Linear(calendar + 10, 48), nn.SiLU())
        self.opening = nn.Linear(48, 1)
        self.local = nn.Linear(features + 14, 48)
        self.gate = nn.Sequential(nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 5))

    def forward(self, x, calendar, store):
        context = self.context(torch.cat([calendar, self.store(store)], dim=-1))
        category = self.family.weight.expand(len(store), -1, -1)
        local = self.local(torch.cat([x, category], dim=-1))
        scores = self.gate(local + context[:, None])
        # 依次取近七日、近二十八日、同星期、同星期促销匹配的营业日均值。
        levels = x[..., [6, 9, 12, 15]]
        base = (levels * scores[..., :4].softmax(-1)).sum(-1)
        # 使用平滑非负函数，避免销量接近零时梯度直接消失。
        demand = F.softplus(base + scores[..., 4], beta=5)
        return self.opening(context), demand


def predict(history, days, steps, seed, device, gated=False, factory=None):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    start = max(71, history.cutoff - days)
    target, store = np.nonzero(history.valid[start:])
    target += start
    if not len(target):
        raise ValueError("训练日期不足，请检查历史数据和回测窗口。")
    origin = target - rng.integers(0, 16, len(target))
    # 分块提取特征，避免一次创建全部历史窗口占满内存。
    chunks = []
    for part in np.array_split(np.arange(len(target)), (len(target) + 1023) // 1024):
        chunks.append(history.features(target[part], store[part], origin[part]))
    inputs = [torch.as_tensor(np.concatenate(group), device=device) for group in zip(*chunks)]
    del chunks
    truth = torch.as_tensor(history.logs[target, store], device=device)
    opened = torch.as_tensor(history.opened[target, store, None], device=device).float()
    network = factory or (WindowGate if gated else DemandNet)
    model = network(len(history.stores), len(history.families),
                      inputs[0].shape[2], inputs[1].shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0001)
    for step in range(steps):
        idx = torch.randint(len(target), (128,), device=device)
        opening, *heads = model(*(v[idx] for v in inputs))
        actual, active = truth[idx], opened[idx]
        loss = F.binary_cross_entropy_with_logits(opening, active)
        if gated:
            # 直接优化对数销量误差，并辅助学习营业条件下的销售水平。
            demand = heads[0]
            loss = 0.2 * loss + (opening.sigmoid() * demand - actual).square().mean()
            loss = loss + 0.3 * (active * (demand - actual).square()).mean()
        else:
            sale, size = heads
            sold = (actual > 0).float()
            expected = sale.sigmoid() * size
            incidence = F.binary_cross_entropy_with_logits(sale, sold, reduction="none")
            loss = loss + (active * ((expected - actual).square() + 0.3 * incidence
                                    + 0.4 * sold * (size - actual).square())).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if (step + 1) % 500 == 0:
            print(f"训练进度 {step + 1}/{steps}，当前批次损失 {loss.item():.5f}", flush=True)

    target = np.repeat(np.arange(history.cutoff, history.cutoff + 16), len(history.stores))
    store = np.tile(np.arange(len(history.stores)), 16)
    future = history.features(target, store, np.full_like(target, history.cutoff))
    model.eval()
    with torch.no_grad():
        opening, *heads = model(*(torch.as_tensor(v, device=device) for v in future))
        demand = heads[0] if gated else heads[0].sigmoid() * heads[1]
        result = opening.sigmoid() * demand
    return result.cpu().numpy().ravel()


def forecast_panel(train, future, stores, holidays, args, repair):
    """复用原项目的促销修复规则，向回测入口返回对数销量。"""
    cutoff = train.date.max()
    days = pd.date_range(cutoff + pd.Timedelta(days=1), periods=16)
    if not days.equals(pd.DatetimeIndex(future.date.unique()).sort_values()):
        raise ValueError("预测期须为训练结束后连续的 16 天。")
    first = max(train.date.min(), cutoff - pd.Timedelta(days=args.history_days + 70))
    dates = pd.date_range(first, days[-1])
    past = train.loc[train.date >= first]
    rows = pd.concat([past, future.drop(columns="sales", errors="ignore")], ignore_index=True)
    rows = rows.set_index(["date", "store_nbr", "family"], verify_integrity=True)
    raw = rows.onpromotion.copy()
    if args.repair_promotions:
        rows["onpromotion"] = repair(rows, dates, dates.get_loc(cutoff))
    history = History(rows, dates, len(dates) - 16, stores, holidays, raw)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前环境未检测到 CUDA，请检查 PyTorch 安装或指定 --device cpu。")
    torch.set_num_threads(min(6, args.threads))
    results = []
    for seed in args.seeds:
        print(f"预测起点 {days[0].date()}，设备 {device}，种子 {seed}", flush=True)
        results.append(predict(history, args.history_days, args.steps, seed, device, args.gated))
    values = np.mean(results, axis=0)
    keys = history.index[-len(values):]
    result = rows.loc[keys, ["id"]].reset_index()[["id", "date"]]
    result["neural"] = values
    return result
