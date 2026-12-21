"""按门店与品类提取历史统计量，直接预测未来每天的对数销量。"""

import argparse

import json

import time

from pathlib import Path

import numpy as np

import pandas as pd

import torch

from torch import nn

from forecast import load_panel, write_submission

from neural_improved import _FeaturePanel, _Rolling

class DirectInputs:
    """销量历史止于预测起点，未来只使用已知排期。"""

    def __init__(self, panel, directory, cutoff):
        # 基础模式仅提供统计特征，不拟合局部回归。
        self.base = _FeaturePanel(panel, directory, cutoff, basket=False, local=False)
        base = self.base
        sales = base.logs.reshape(cutoff, base.n_store, base.n_family)
        valid = base.valid.reshape(sales.shape)
        schedule = base.promo.reshape(-1, base.n_store, base.n_family)
        self.relative_promo = schedule - schedule.mean(axis=1, keepdims=True)
        self.chain_promo = schedule.mean(axis=1)
        self.basket_ids = [panel.families.tolist().index(name) for name in
                           ('BEVERAGES', 'BREAD/BAKERY', 'CLEANING', 'DAIRY', 'DELI', 'EGGS',
                            'FROZEN FOODS', 'GROCERY I', 'HOME CARE', 'MEATS', 'PERSONAL CARE',
                            'POULTRY', 'PRODUCE', 'LIQUOR,WINE,BEER')]
        self.groups = []
        stores = pd.read_csv(directory/'stores.csv').set_index('store_nbr').loc[panel.stores]
        for field in ('type', 'state'):
            codes, labels = pd.factorize(stores[field], sort=True)
            means = np.zeros((cutoff, len(labels), base.n_family), dtype='float32')
            for group in range(len(labels)):
                selected = codes == group
                means[:, group] = sales[:, selected].sum(1) / valid[:, selected].sum(1).clip(min=1)
            history = means.reshape(cutoff, -1)
            self.groups.append((codes, _Rolling(history), _Rolling(history, 7)))
        store_history = sales[:, :, self.basket_ids].mean(axis=2)
        self.store_daily = _Rolling(store_history)
        self.store_weekly = _Rolling(store_history, 7)
        self.store_open = _Rolling(valid.any(2))
        self.store_open_weekly = _Rolling(valid.any(2), 7)

    def features(self, origin, target, series):
        base = self.base
        descriptive, cat = base.features(origin, target, series)
        # 原首列是预计算的季节预测。
        # 去除首列，保留滚动水平、滞后差、促销和日期。
        store, family = np.divmod(series, base.n_family)
        weekday_end = origin + (target-origin) % 7
        cols = [descriptive[:, 1:]]
        for codes, sums, weekly in self.groups:
            idx = codes[store]*base.n_family + family
            level = sums.total(origin, idx, 28)/28
            cols.extend((level, sums.total(origin, idx, 7)/7-level,
                         weekly.total(weekday_end, idx, 8)/8-level,
                         sums.total(np.maximum(target-361, 0), idx, 7)/7-level))
        for window in (7, 28, 91):
            count = self.store_open.total(origin, store, window)
            cols.append(self.store_daily.total(origin, store, window)/count.clip(min=1))
        n = self.store_open_weekly.total(weekday_end, store, 13)
        cols.append(self.store_weekly.total(weekday_end, store, 13)/n.clip(min=1))
        cols.extend((self.relative_promo[target, store][:, self.basket_ids],
                     self.chain_promo[target][:, self.basket_ids]))
        for delay in (1, 2, 3, 4, 8):
            day = weekday_end - delay*7
            cols.extend((base.promo[day, series], base.holiday[day, store, 0]))
        # 匹配样本反映不同促销强度下的波动。
        # 将各项统计分别输入网络学习依赖关系。
        for age in (28, 91):
            starts = origin - age
            promo = base.sum_promo.total(origin, series, age)
            cols.extend((promo/base.n.total(origin, series, age).clip(min=1),
                         base.store_promo[starts, store]))
        for age in (364, 371):
            day = target - age
            safe = np.maximum(day, 0)
            present = (day >= 0) & base.valid[safe, series]
            cols.extend((np.where(present, base.logs[safe, series], 0), present,
                         np.where(day >= 0, base.promo[safe, series], 0)))
        cols.extend((base.promo[np.maximum(target-1, 0), series],
                     base.promo[np.minimum(target+1, origin+base.horizon-1), series]))
        return np.column_stack(cols).astype('float32'), cat

    def training_arrays(self, seed, samples):
        base = self.base
        rng = np.random.default_rng(seed)
        target = rng.integers(max(210, base.cutoff-1020), base.cutoff, size=samples)
        recent = rng.random(samples) < .42
        target[recent] = rng.integers(max(210, base.cutoff-300), base.cutoff, size=recent.sum())
        origin = target - rng.integers(base.horizon, size=samples)
        series = rng.integers(base.logs.shape[1], size=samples)
        use = base.valid[target, series]
        origin, target, series = origin[use], target[use], series[use]
        x, c = None, None
        for start in range(0, len(series), 32768):
            sl = slice(start, start+32768)
            values, categories = self.features(origin[sl], target[sl], series[sl])
            if x is None:
                x = np.empty((len(series), values.shape[1]), dtype=np.float32)
                c = np.empty((len(series), categories.shape[1]), dtype=np.int32)
            x[sl] = values
            c[sl] = categories
        return x, c, base.logs[target, series]

class CategoryDirectRegressor(nn.Module):
    """两个门控残差块结合数值与隐层特征预测对数销量。"""

    def __init__(self, numeric_width, n_stores, n_families, width=128):
        super().__init__()
        cat_sizes = (n_stores, n_families, n_stores*n_families, 7, 12)
        dims = (12, 16, 8, 6, 4)
        self.ids = nn.ModuleList(nn.Embedding(n, d) for n, d in zip(cat_sizes, dims))
        self.project = nn.Linear(numeric_width + sum(dims), width)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                          nn.Dropout(.06), nn.Linear(width, width))
            for _ in range(2)])
        self.gate = nn.Embedding(n_families, 2 * width)
        nn.init.zeros_(self.gate.weight)
        self.hidden_readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.SiLU())
        self.output = nn.Linear(numeric_width + 64, 1)
        self.family_readout = nn.Embedding(n_families, 64)
        nn.init.zeros_(self.family_readout.weight)

    def forward(self, x, c):
        embeddings = [e(c[:, j]) for j, e in enumerate(self.ids)]
        h = self.project(torch.cat([x, *embeddings], dim=1))
        gates = 1.0 + self.gate(c[:, 1]).tanh()
        for block, gate in zip(self.blocks, gates.chunk(2, dim=1)):
            h = h + block(h)*gate
        features = self.hidden_readout(h)
        shared = self.output(torch.cat((x, features), dim=1)).squeeze(1)
        return shared + (features * self.family_readout(c[:, 1])).sum(1)

def _device(device):
    if device == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    return device

def predict_direct(panel, data_dir, cutoff, device='auto', seed=271, steps=2600,
                   samples=1100000, batch_size=1536):
    """为各日各店各品类生成非负销量预测。"""
    device = _device(device)
    if device == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(seed)
    started = time.monotonic()
    data = DirectInputs(panel, Path(data_dir), cutoff)
    values, categories, target = data.training_arrays(seed, samples)
    center = values.mean(axis=0, dtype=np.float64).astype('float32')
    scale = values.std(axis=0, dtype=np.float64).clip(.05).astype('float32')
    np.subtract(values, center, out=values)
    np.divide(values, scale, out=values)
    np.clip(values, -12, 12, out=values)
    x = torch.from_numpy(values).to(device)
    c = torch.from_numpy(categories).to(device)
    y = torch.from_numpy(target).to(device)
    model = CategoryDirectRegressor(values.shape[1], len(panel.stores), len(panel.families)).to(device)
    print(f'{len(values):,} training rows x {values.shape[1]} inputs; '
          f'{sum(p.numel() for p in model.parameters()):,} parameters; '
          f'prepared in {time.monotonic()-started:.1f}s', flush=True)
    del values, categories, target
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0014, weight_decay=.008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.000065)
    for step in range(steps):
        ix = torch.randint(len(y), (batch_size,), device=device)
        loss = (model(x[ix], c[ix])-y[ix]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
        schedule.step()
        if step in (99, 999) or step+1 == steps:
            print(f'{step+1}/{steps} updates; train batch log RMSE={loss.item()**.5:.4f}; '
                  f'{time.monotonic()-started:.1f}s', flush=True)
    del x, c, y
    series = np.tile(np.arange(panel.sales.shape[1]), panel.horizon)
    days = np.repeat(np.arange(cutoff, cutoff+panel.horizon), panel.sales.shape[1])
    values, cats = data.features(np.full_like(days, cutoff), days, series)
    values = np.clip((values-center)/scale, -12, 12)
    outputs = []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(values), 4096):
            x = torch.from_numpy(values[i:i+4096]).to(device)
            c = torch.from_numpy(cats[i:i+4096]).to(device)
            outputs.append(model(x, c).cpu().numpy())
    prediction = np.expm1(np.maximum(0, np.concatenate(outputs))).reshape(panel.horizon, -1)
    if not np.isfinite(prediction).all():
        raise ValueError('Non-finite direct neural forecast')
    return prediction