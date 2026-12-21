"""计算日历特征、滚动统计量和同星期历史特征。"""

import argparse

from pathlib import Path

import numpy as np

import pandas as pd

import torch

from torch import nn

from forecast import load_panel, write_submission

class _Rolling:
    """普通或同星期前缀和均不包含右端点。"""

    def __init__(self, values, stride=1):
        self.stride = stride
        self.prefix = np.zeros((len(values) + stride, values.shape[1]), dtype=np.float32)
        for offset in range(stride):
            np.cumsum(values[offset::stride], axis=0, dtype=np.float32,
                      out=self.prefix[stride + offset::stride])

    def total(self, end, index, length):
        lower = np.maximum(end - self.stride * length, end % self.stride)
        return self.prefix[end, index] - self.prefix[lower, index]

class _LocalDemand:
    """对各序列按已知日变量做滚动回归。每周只使用此前销量，结合长短两种历史长度。"""

    def __init__(self, fp):
        from collections import deque

        self.fp = fp
        n_series = fp.n_store * fp.n_family
        n_weeks = fp.cutoff//7
        dummy = self.inputs(np.array([0]), np.array([0]))
        n_dim = dummy.shape[1]
        windows = (13,39)
        self.coef = {n:np.zeros((n_weeks+1,n_series,n_dim), dtype='float32') for n in windows}
        rings = deque(maxlen=max(windows))
        mom = {n:np.zeros((n_series,n_dim,n_dim+1),dtype='float64') for n in windows}
        dates = np.tile(np.arange(7),n_series)
        series = np.repeat(np.arange(n_series),7)
        diag = np.arange(n_dim)
        for w in range(n_weeks):
            tt = w*7 + dates
            x = self.inputs(tt, series).reshape(n_series,7,n_dim)
            keep = fp.valid[tt,series].reshape(n_series,7,1)
            y = fp.logs[tt,series].reshape(n_series,7,1)
            xy = np.concatenate((x,y),axis=2)
            block = np.swapaxes(x*keep,1,2) @ xy
            for n in windows:
                if len(rings) >= n:
                    mom[n] -= rings[-n]
                mom[n] += block
                gram = mom[n][:,:,:n_dim].copy()
                penalty = np.maximum(gram[:,diag,diag],0)*.015 + 2.2
                penalty[:,0] = .05
                gram[:,diag,diag] += penalty
                self.coef[n][w+1] = np.linalg.solve(gram, mom[n][:,:,n_dim:])[:,:,0]
            rings.append(block)

    def inputs(self, target, series):
        f = self.fp
        store, family = np.divmod(series,f.n_family)
        dow = f.weekday[target]
        lp = f.promo[target,series]
        traffic = f.relative_basket[target,store]
        cols = [np.ones(len(series)), np.eye(7,dtype='float32')[dow], lp,
                np.minimum(lp,1.), f.family_promo[target,family], f.traffic[target,store],
                traffic[:,[0,3,7,12]], f.holiday[target,store,:2], f.calendar[target,5:9]]
        return np.column_stack(cols).astype('float32')

    def predict(self, origin, target, series):
        x = self.inputs(target,series)
        return [np.sum(x * c[origin//7,series], axis=1) for c in self.coef.values()]

def _known_calendar(panel, directory):
    dates = pd.DatetimeIndex(panel.dates)
    stores = pd.read_csv(directory / 'stores.csv').set_index('store_nbr').loc[panel.stores]
    events = pd.read_csv(directory / 'holidays_events.csv', parse_dates=['date'])
    # 调休工作日补偿假期，已转移节日原日期正常营业。
    flags = np.zeros((len(dates), len(stores), 5), dtype=np.float32)
    for event in events.itertuples():
        day = dates.get_indexer([event.date])[0]
        if day < 0 or event.transferred or event.type == 'Event':
            continue
        relevant = np.ones(len(stores), dtype=bool)
        if event.locale == 'Local':
            relevant = stores.city.to_numpy() == event.locale_name
        elif event.locale == 'Regional':
            relevant = stores.state.to_numpy() == event.locale_name
        feature = (2 if event.type == 'Work Day' else
                   0 if event.locale == 'National' else 1)
        flags[day, relevant, feature] = 1
    flags[1:, :, 3] = flags[:-1, :, 0]
    flags[:-1, :, 4] = flags[1:, :, 0]
    day = dates.day.to_numpy()
    length = dates.days_in_month.to_numpy()
    theta = 2 * np.pi * (dates.dayofyear.to_numpy() - 1) / 365.25
    pay_distance = np.minimum.reduce([abs(day - 15), day, length - day])
    cols = [day / 31, np.sin(theta), np.cos(theta), np.sin(2 * theta), np.cos(2 * theta),
            np.sin(2*np.pi * day/15.25), np.cos(2*np.pi * day/15.25),
            (day == 15) | (day == length), pay_distance / 8, day <= 4, day >= length - 3,
            (dates.month == 12) & (day >= 19), (dates.month == 1) & (day < 4)]
    return np.stack(cols, axis=1).astype('float32'), flags

class _FeaturePanel:
    def __init__(self, panel, directory, cutoff, basket=False, local=False):
        # 只有促销排期和日历可跨越预测起点。
        # 训练时按各样本的预测起点截断历史。
        history = panel.sales[:cutoff]
        self.cutoff = cutoff
        self.n_store = len(panel.stores)
        self.n_family = len(panel.families)
        self.horizon = panel.horizon
        store_open = np.nansum(history.reshape(-1, self.n_store, self.n_family), axis=2) > 0
        self.valid = np.isfinite(history) & np.repeat(store_open, self.n_family, axis=1)
        self.logs = np.log1p(np.where(self.valid, history, 0))
        self.n = _Rolling(self.valid)
        self.week_n = _Rolling(self.valid, 7)
        self.sales = _Rolling(self.logs)
        self.week_sales = _Rolling(self.logs, 7)
        self.square = _Rolling(self.logs ** 2)
        self.positive = _Rolling(self.logs > 0)
        self.promo = np.log1p(panel.promos[:cutoff + panel.horizon])
        self.promoted_sales = _Rolling(self.logs * (self.promo[:cutoff] > 0))
        self.promoted_n = _Rolling(self.valid & (self.promo[:cutoff] > 0))
        self.week_promo = _Rolling(self.promo[:cutoff] * self.valid, 7)
        self.sum_promo = _Rolling(self.promo[:cutoff] * self.valid)
        schedule = panel.promos[:cutoff + panel.horizon].reshape(-1, self.n_store, self.n_family)
        self.family_promo = np.log1p(schedule.mean(axis=1))
        self.store_promo = np.log1p(schedule.mean(axis=2))
        self.family_active = (schedule > 0).mean(axis=1)
        self.store_active = (schedule > 0).mean(axis=2)
        self.calendar, self.holiday = _known_calendar(panel, directory)
        self.weekday = pd.DatetimeIndex(panel.dates).dayofweek.to_numpy()
        self.month = pd.DatetimeIndex(panel.dates).month.to_numpy() - 1
        self.logs_family = np.divide(
            self.logs.reshape(-1, self.n_store, self.n_family).sum(axis=1),
            self.valid.reshape(-1, self.n_store, self.n_family).sum(axis=1).clip(min=1))
        self.group = _Rolling(self.logs_family)
        self.week_group = _Rolling(self.logs_family, 7)
        self.basket = basket
        if basket:
            # 店内高频促销品类可提供客流信号。
            # 即使目标品类没有促销也可使用。
            names = ['BEVERAGES', 'BREAD/BAKERY', 'CLEANING', 'DAIRY', 'DELI', 'EGGS',
                     'FROZEN FOODS', 'GROCERY I', 'HOME CARE', 'MEATS', 'PERSONAL CARE',
                     'POULTRY', 'PRODUCE', 'LIQUOR,WINE,BEER']
            ids = [list(panel.families).index(name) for name in names]
            log_basket = np.log1p(schedule[:, :, ids])
            self.relative_basket = log_basket - log_basket.mean(axis=1, keepdims=True)
            self.daily_basket = log_basket.mean(axis=1)
            raw_traffic = self.relative_basket.mean(axis=2)
            self.traffic = raw_traffic
            self.traffic_history = _Rolling(raw_traffic)
            historical_promo = self.promo[:cutoff]
            self.promo_squared = _Rolling(historical_promo**2 * self.valid)
            self.promo_sales = _Rolling(historical_promo * self.logs)
            self.regional_f = {}
            stores = pd.read_csv(directory/'stores.csv').set_index('store_nbr').loc[panel.stores]
            for column in ('type', 'state'):
                codes, names = pd.factorize(stores[column], sort=True)
                regional = np.empty((cutoff,len(names),self.n_family),dtype=np.float32)
                for group_no in range(len(names)):
                    choose = codes == group_no
                    count = self.valid.reshape(-1,self.n_store,self.n_family)[:,choose].sum(1)
                    regional[:,group_no] = self.logs.reshape(-1,self.n_store,self.n_family)[:,choose].sum(1)/count.clip(min=1)
                regional = regional.reshape(cutoff, -1)
                self.regional_f[column] = (codes, _Rolling(regional), _Rolling(regional, 7))
        self.local = _LocalDemand(self) if local else None

    def features(self, origin, target, series):
        store, family = np.divmod(series, self.n_family)
        # 同星期前缀的右端是最后一个匹配日之后一周。
        weekday_end = origin + (target - origin) % 7
        count = {k:self.n.total(origin, series, k).clip(min=1) for k in (3, 7, 14, 28, 56, 91, 182, 364)}
        level = {k:self.sales.total(origin, series, k)/n for k, n in count.items()}
        wn = {k:self.week_n.total(weekday_end, series, k).clip(min=1) for k in (2, 4, 8, 13, 26)}
        weekly = {k:self.week_sales.total(weekday_end, series, k)/n for k, n in wn.items()}
        center = level[28]
        anchor = center + .35*(weekly[4] - center) + .65*(weekly[13] - level[91])
        cols = [anchor, center, (target - origin + 1)/self.horizon]
        cols += [value - center for k, value in level.items() if k != 28]
        cols += [value - center for value in weekly.values()]
        for k in (7, 28, 91):
            var = self.square.total(origin, series, k)/count[k] - level[k]**2
            cols += [np.sqrt(var.clip(min=0)), self.positive.total(origin, series, k)/count[k]]
        for k in (28, 91):
            num = self.promoted_n.total(origin, series, k)
            log_sum = self.promoted_sales.total(origin, series, k)
            # 稀疏促销组向该序列的滚动均值收缩。
            cols += [(log_sum + 3*level[k])/(num + 3) - center,
                     (self.sales.total(origin, series, k) - log_sum + 3*level[k])/(count[k] - num + 3) - center,
                     num/count[k]]
        for lag in (1, 2, 3, 4):
            day = weekday_end - lag * 7
            cols += [np.where(self.valid[day, series], self.logs[day, series]-center, 0)]
        promo = self.promo[target, series]
        week_p = self.week_promo.total(weekday_end, series, 8)/wn[8]
        cols += [promo, promo>0, promo-week_p,
                 promo-self.sum_promo.total(origin, series, 28)/count[28],
                 self.family_promo[target, family], self.store_promo[target, store],
                 self.family_active[target, family], self.store_active[target, store]]
        # 去年同期窗口最晚结束于样本日期前340天。
        family_level = self.group.total(origin, family, 28)/28
        cols += [family_level, self.group.total(origin, family, 7)/7-family_level,
                 self.week_group.total(weekday_end, family, 8)/8-family_level]
        for age in (364, 728):
            for radius in (3, 10):
                end = np.maximum(target - age + radius + 1, 0)
                length = 2*radius + 1
                n = self.n.total(end, series, length)
                mu = (self.sales.total(end, series, length) + center)/(n+1)
                cols += [mu-center, self.group.total(end, family, length)/length - family_level]
        if self.basket:
            cols += [self.relative_basket[target, store], self.daily_basket[target],
                     self.traffic[target, store] - self.traffic_history.total(origin, store, 56)/56,
                     self.promo[np.maximum(target-1,0), series],
                     self.promo[np.minimum(target+1, origin+self.horizon-1), series]]
            for k in (28, 91, 364):
                ep = self.sum_promo.total(origin,series,k) / count[k]
                vp = self.promo_squared.total(origin,series,k)/count[k] - ep**2
                cov = self.promo_sales.total(origin,series,k)/count[k] - ep*level[k]
                slope = np.clip(cov/(np.maximum(vp,0)+.08), -1.25, 2.5)
                cols += [slope, np.clip(slope*(promo-ep), -3.5, 4.5)]
            for codes, daily, wday in self.regional_f.values():
                idx = codes[store]*self.n_family + family
                reg_level = daily.total(origin,idx,28)/28
                cols += [reg_level, daily.total(origin,idx,7)/7-reg_level,
                         wday.total(weekday_end,idx,8)/8-reg_level,
                         daily.total(np.maximum(target-364+4,0),idx,7)/7-reg_level]
        if self.local is not None:
            cols += [pred-center for pred in self.local.predict(origin,target,series)]
        x = np.column_stack(cols + [self.calendar[target], self.holiday[target, store]]).astype(np.float32)
        cat = np.column_stack([store, family, series, self.weekday[target], self.month[target]]).astype(np.int32)
        return x, cat

    def samples(self, seed, size):
        rng = np.random.default_rng(seed)
        # 仅使用历史标签并提高近期促销样本的抽样频率。
        target = rng.integers(max(198, self.cutoff-950), self.cutoff, size)
        recent = rng.random(size) < .45
        target[recent] = rng.integers(max(198, self.cutoff-280), self.cutoff, recent.sum())
        lag = rng.integers(0, self.horizon, size)
        origin = target - lag
        series = rng.integers(0, self.logs.shape[1], size)
        valid = self.valid[target, series]
        origin, target, series = origin[valid], target[valid], series[valid]
        x_chunks, c_chunks = [], []
        for i in range(0, len(series), 40000):
            sl = slice(i, i+40000)
            x, c = self.features(origin[sl], target[sl], series[sl])
            x_chunks.append(x)
            c_chunks.append(c)
        return np.concatenate(x_chunks), np.concatenate(c_chunks), self.logs[target, series]