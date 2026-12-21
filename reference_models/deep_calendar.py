"""用日历、促销和历史销量估计门店各品类随时间变化的需求水平。"""

import argparse

import json

from pathlib import Path

import numpy as np

import pandas as pd

import torch

from torch import nn

from forecast import load_panel, write_submission

from neural_improved import _known_calendar

class CalendarExamples:
    def __init__(self, panel, directory, cutoff, spacing, years=3):
        self.cutoff = cutoff
        self.horizon = panel.horizon
        self.start = max(0, cutoff - 365 * years)
        dates = pd.DatetimeIndex(panel.dates[self.start:cutoff + panel.horizon])
        self.ns, self.nf = len(panel.stores), len(panel.families)
        hist = panel.sales[self.start:cutoff].reshape(-1, self.ns, self.nf)
        valid = np.isfinite(hist) & (np.nansum(hist, axis=2, keepdims=True) > 0)
        logs = np.where(valid, np.log1p(hist), 0).astype('float32')
        self.target = torch.from_numpy(logs)
        self.valid = torch.from_numpy(valid)
        self.day, self.store = np.where(valid.any(axis=-1))
        self.nt = len(hist)
        # 最后一个节点放在预测前半个间隔处。
        # 这样末端水平有双侧支撑，无需线性外推。
        coords = np.arange(len(dates)) - self.nt + 1 + spacing // 2
        self.last_knot = int(np.ceil(-coords[0] / spacing))
        position = np.clip(coords / spacing + self.last_knot, 0, self.last_knot)
        self.knots = torch.from_numpy(position.astype('float32'))
        # 使用局部区间的历史销量初始化需求水平。
        # 联合优化各节点、日历和促销效应。
        levels = np.zeros((self.last_knot + 1, self.ns, self.nf), dtype='float32')
        count = np.zeros_like(levels)
        for day, group in enumerate(np.rint(position[:self.nt]).astype(int)):
            levels[group] += logs[day]
            count[group] += valid[day]
        levels /= count.clip(min=1)
        self.initial_levels = torch.from_numpy(levels)
        cal, hol = _known_calendar(panel, directory)
        cal = cal[self.start:cutoff+panel.horizon]
        hol = hol[self.start:cutoff+panel.horizon]
        monthday = dates.day.to_numpy()
        wage_phase = np.where(monthday < 16, monthday - 1, monthday - 16)
        wage_phase = wage_phase / np.where(monthday < 16, 15, dates.days_in_month.to_numpy() - 15)
        phase = 2*np.pi*wage_phase
        annual = 2*np.pi*dates.dayofyear.to_numpy()/365.25
        Fourier = [a(k*b) for b,n in ((phase,4),(annual,4)) for k in range(1,n+1)
                   for a in (np.sin,np.cos)]
        self.cal = torch.from_numpy(np.column_stack([cal,*Fourier]).astype('float32'))
        self.hol = torch.from_numpy(hol)
        self.weekdays = torch.tensor(dates.dayofweek.to_numpy(),dtype=torch.long)
        meta = pd.read_csv(directory/'stores.csv').set_index('store_nbr').loc[panel.stores]
        self.store_type = torch.tensor(pd.factorize(meta['type'],sort=True)[0],dtype=torch.long)
        self.store_state = torch.tensor(pd.factorize(meta['state'],sort=True)[0],dtype=torch.long)
        counts = panel.promos[self.start:cutoff+panel.horizon].reshape(-1,self.ns,self.nf)
        p = np.log1p(counts)
        peers = np.empty_like(p)
        for group in meta['type'].unique():
            choice = meta['type'].to_numpy() == group
            peers[:,choice] = p[:,choice].mean(axis=1,keepdims=True)
        # 相邻工作日仅使用已知促销数量。
        lag = np.maximum(np.arange(len(dates)) - 7,0)
        chain = p.mean(axis=1,keepdims=True)
        self.promo = torch.from_numpy(np.stack(np.broadcast_arrays(p,p-chain,p-peers,
                               p[lag],chain,peers,(p>0).astype('float32')),axis=-1))
        self.wide = torch.from_numpy(np.concatenate([p-chain, np.broadcast_to(chain,p.shape)],axis=-1))

    def batch(self, day, store):
        return (self.knots[day],self.weekdays[day],store,self.store_type[store],self.store_state[store],
                self.cal[day],self.hol[day,store],self.promo[day,store],self.wide[day,store])

class CalendarTrajectoryNet(nn.Module):
    """正则化的日历需求轨迹网络。"""
    def __init__(self, examples):
        super().__init__()
        e = examples
        self.levels = nn.Parameter(e.initial_levels.clone())
        self.nknots = len(e.initial_levels)
        self.week = nn.Parameter(torch.zeros(e.ns, 7, e.nf))
        self.promo_slope = nn.Parameter(torch.zeros(e.ns,e.nf))
        self.series = nn.Parameter(torch.zeros(e.ns,e.nf,10))
        self.family = nn.Parameter(torch.randn(1,e.nf,14)*.2)
        self.dow = nn.Embedding(7,6)
        self.store = nn.Embedding(e.ns,8)
        self.kind = nn.Embedding(int(e.store_type.max())+1,5)
        self.state = nn.Embedding(int(e.store_state.max())+1,5)
        self.schedule = nn.Sequential(nn.Linear(e.wide.shape[-1],48),nn.SiLU(),nn.Linear(48,24))
        nc = e.cal.shape[1] + e.hol.shape[-1] + 6 + 8 + 5 + 5 + 24
        self.calendar = nn.Sequential(nn.Linear(nc,64),nn.SiLU(),nn.Linear(64,48))
        self.response = nn.Sequential(nn.Linear(e.promo.shape[-1]+14+10,48),nn.SiLU(),nn.Linear(48,48))
        self.hidden = nn.Sequential(nn.Linear(48,64),nn.SiLU(),nn.Linear(64,48))
        self.readout = nn.Linear(48,1)
        self.family_head = nn.Parameter(torch.zeros(1,e.nf,48))

    def forward(self, pos, dow, store, kind, state, cal, hol, p, wide):
        left=pos.long()
        right=(left+1).clamp_max(self.nknots-1)
        frac=pos.remainder(1).unsqueeze(1)
        level=self.levels[left,store]*(1-frac) + self.levels[right,store]*frac
        inputs=torch.cat((self.dow(dow),self.store(store),self.kind(kind),self.state(state),
                          cal,hol,self.schedule(wide)),dim=1)
        family=self.family.expand(len(store),-1,-1)
        h=self.calendar(inputs).unsqueeze(1) + self.response(torch.cat((p,family,self.series[store]),dim=-1))
        h=h+self.hidden(h)
        effect=self.readout(h).squeeze(-1)+(self.family_head*h).sum(-1)
        return level+self.week[store,dow]+self.promo_slope[store]*p[...,0]+effect

    def penalty(self,knot,store,coef):
        # 平滑短期波动，同时允许商品组合持续变化。
        delta1=self.levels[knot,store]-self.levels[knot-1,store]
        delta2=delta1-self.levels[knot-1,store]+self.levels[knot-2,store]
        return coef*(delta1.square().mean()+.35*delta2.square().mean()) + (
            .004*self.week[store].square().mean()+.008*self.promo_slope[store].square().mean())

def train_calendar(panel, data_dir, cutoff, steps=2600, spacing=21, smoothing=.16, seed=313, threads=2):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    e=CalendarExamples(panel,Path(data_dir),cutoff,spacing)
    net=CalendarTrajectoryNet(e)
    level_id=id(net.levels)
    optimizer=torch.optim.AdamW([{'params':[p for p in net.parameters() if id(p)!=level_id],'lr':.0025},
                                 {'params':[net.levels],'lr':.023}],weight_decay=0.)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00025)
    days=torch.from_numpy(e.day)
    stores=torch.from_numpy(e.store)
    # 覆盖可用日期，并增加近期样本比例。
    recent=torch.nonzero(days>=e.nt-250).flatten()
    net.train()
    for step in range(steps):
        i=torch.cat([torch.randint(len(days),(96,)),recent[torch.randint(len(recent),(48,))]])
        d,s=days[i],stores[i]
        y=net(*e.batch(d,s))
        valid=e.valid[d,s]
        loss=((y-e.target[d,s]).square()*valid).sum()/valid.sum()
        knot=torch.randint(2,e.last_knot+1,(160,))
        store=torch.randint(e.ns,(160,))
        loss=loss+net.penalty(knot,store,smoothing)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.5)
        optimizer.step()
        schedule.step()
    return e, net.eval()

def predict_calendar(panel, data_dir, cutoff, steps=2600, spacing=21, smoothing=.16, seed=313, threads=2):
    e, net = train_calendar(panel, data_dir, cutoff, steps, spacing, smoothing, seed, threads)
    days=torch.arange(e.nt,e.nt+panel.horizon).repeat_interleave(e.ns)
    stores=torch.arange(e.ns).repeat(panel.horizon)
    with torch.inference_mode():
        z=torch.cat([net(*e.batch(d,s)) for d,s in zip(days.split(160),stores.split(160))])
    return np.expm1(z.numpy().clip(min=0)).reshape(panel.horizon,-1)