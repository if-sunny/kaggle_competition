"""联合预测同一门店各品类的销量，共享门店层面的信息。"""

import argparse

import json

from pathlib import Path

import time

import numpy as np

import pandas as pd

import torch

from torch import nn

from forecast import load_panel, write_submission

from neural_improved import _known_calendar

def cumulative(values, stride=1):
    prefix = np.zeros((len(values) + stride, *values.shape[1:]), dtype=np.float32)
    for off in range(stride):
        np.cumsum(values[off::stride], axis=0, dtype=np.float32, out=prefix[off+stride::stride])
    return prefix

class StoreHistory:
    """销量统计止于预测起点，日历和促销排期已知。"""

    def __init__(self, panel, data_dir, cutoff):
        self.cutoff = cutoff
        self.horizon = panel.horizon
        self.nstore, self.nfam = len(panel.stores), len(panel.families)
        shape = (-1, self.nstore, self.nfam)
        sales = panel.sales[:cutoff].reshape(shape)
        opened = np.nansum(sales, axis=-1) > 0
        self.valid = np.isfinite(sales) & opened[:, :, None]
        self.opened = opened
        self.log = np.where(self.valid, np.log1p(sales), 0.).astype(np.float32)
        self.schedule = np.log1p(panel.promos[:cutoff+panel.horizon].reshape(shape))
        self.schedule_family = self.schedule.mean(axis=1)
        self.sales_totals = {d:cumulative(self.log, d) for d in (1,7)}
        self.counts = {d:cumulative(self.valid, d) for d in (1,7)}
        self.promo_total = cumulative(self.schedule[:cutoff] * self.valid)
        promo_day = (self.schedule[:cutoff] > 0) & self.valid
        self.promo_sales = cumulative(self.log * promo_day)
        self.promo_count = cumulative(promo_day)
        self.square = cumulative(self.log**2)
        family_mean = self.log.sum(axis=1) / np.maximum(1, self.valid.sum(axis=1))
        self.family_total = cumulative(family_mean)
        self.family_week = cumulative(family_mean,7)
        self.calendar, self.holiday = _known_calendar(panel,data_dir)
        dates = pd.DatetimeIndex(panel.dates)
        self.dow = dates.dayofweek.to_numpy()
        self.month = dates.month.to_numpy()-1
        meta = pd.read_csv(data_dir/'stores.csv').set_index('store_nbr').loc[panel.stores]
        self.store_kind = pd.Categorical(meta['type']).codes.copy().astype(np.int64)
        # 同类型门店共享开学季等销售规律。
        self.peer_daily = []
        self.peer_week = []
        for kind in sorted(set(self.store_kind)):
            subset = self.store_kind == kind
            mean_log = self.log[:,subset].sum(axis=1) / np.maximum(1, self.valid[:,subset].sum(axis=1))
            self.peer_daily.append(cumulative(mean_log))
            self.peer_week.append(cumulative(mean_log, 7))
        self.peer_daily = np.stack(self.peer_daily)
        self.peer_week = np.stack(self.peer_week)

    def features(self, origin,target,store):
        # 同星期窗口右端为起点前最近同星期日期的下一周。
        weekday_end = origin+(target-origin)%7
        def difference(prefix,end,back):
            return prefix[end,store]-prefix[np.maximum(end-back,0),store]
        def mean(end,n,stride=1):
            totals,counts = self.sales_totals[stride],self.counts[stride]
            left=np.maximum(end-stride*n,end%stride)
            return (totals[end,store]-totals[left,store])/np.maximum(1,counts[end,store]-counts[left,store])
        daily={n:mean(origin,n) for n in (3,7,14,28,56,91,182,365)}
        weekly={n:mean(weekday_end,n,7) for n in (2,4,8,13,26)}
        mu=daily[28]
        p=self.schedule[target,store]
        family_p = self.schedule_family[target]
        prior=difference(self.promo_total,origin,28)/np.maximum(1,difference(self.counts[1],origin,28))
        vec=[mu, *[daily[k]-mu for k in (3,7,14,56,91,182,365)],
             *[weekly[k]-mu for k in (2,4,8,13,26)], p,p-family_p,family_p,p-prior,prior]
        for k in (1,2,3,4):
            lag=weekday_end-7*k
            vec.extend((np.where(self.valid[lag,store],self.log[lag,store]-mu,0),self.schedule[lag,store]-p))
        for n in (28,91):
            count=difference(self.counts[1],origin,n)
            promo_n=difference(self.promo_count,origin,n)
            vec.extend((np.sqrt(np.maximum(0,difference(self.square,origin,n)/np.maximum(count,1)-daily[n]**2)),
                        (difference(self.promo_sales,origin,n)+3*daily[n])/(promo_n+3)-mu,
                        promo_n/np.maximum(count,1)))
        for past in (364,728):
            end=np.maximum(0,target-past+8)
            vec.append(mean(end,15)-mu)
        group=(self.family_total[origin]-self.family_total[origin-28])/28
        weekly_group=(self.family_week[weekday_end]-self.family_week[weekday_end-7*8])/8
        vec.extend((group,weekly_group-group,
                    self.schedule[np.maximum(0,target-1),store]-p,
                    self.schedule[np.minimum(origin+self.horizon-1,target+1),store]-p))
        kind = self.store_kind[store]
        peer = self.peer_daily
        peer_mu = (peer[kind,origin] - peer[kind,origin-28]) / 28
        peer_wk = (self.peer_week[kind,weekday_end] - self.peer_week[kind,weekday_end-56]) / 8
        vec.extend((peer_mu, peer_wk-peer_mu))
        for age in (364, 728):
            for width in (7, 35):
                end = np.maximum(target-age+width//2+1,0)
                peer_last_year = (peer[kind,end] - peer[kind,np.maximum(end-width,0)]) / width
                vec.append(peer_last_year-peer_mu)
        for n in (7,28):
            active = difference(self.counts[1],origin,n)/n
            vec.append(active)
        x=np.stack(vec,axis=-1)
        weekday=(target-origin+1)/self.horizon
        context=np.concatenate((self.calendar[target],self.holiday[target,store],weekday[:,None]),axis=1)
        ids=np.column_stack((store,self.dow[target],self.month[target],self.store_kind[store]))
        return x.astype('float32'),context.astype('float32'),ids

    def sampled_training(self,rng,n):
        target=rng.integers(max(200,self.cutoff-1000),self.cutoff,n)
        recent=rng.random(n)<.48
        target[recent]=rng.integers(max(200,self.cutoff-290),self.cutoff,recent.sum())
        origin=target-rng.integers(self.horizon,size=n)
        store=rng.integers(self.nstore,size=n)
        keep=self.opened[target,store]
        target,origin,store=target[keep],origin[keep],store[keep]
        first=self.features(origin[:1],target[:1],store[:1])
        tensors=[np.empty((len(store),*a.shape[1:]),dtype=a.dtype) for a in first]
        for left in range(0,len(store),512):
            sl=slice(left,left+512)
            for dest,value in zip(tensors,self.features(origin[sl],target[sl],store[sl])):
                dest[sl]=value
        return [torch.from_numpy(a) for a in (*tensors,self.log[target,store],self.valid[target,store])]

    def test_features(self):
        target=np.repeat(np.arange(self.cutoff,self.cutoff+self.horizon),self.nstore)
        store=np.tile(np.arange(self.nstore),self.horizon)
        return [torch.from_numpy(a) for a in self.features(np.full_like(target,self.cutoff),target,store)]

class StoreContextNet(nn.Module):
    """联合训练门店上下文与直接需求预测。"""

    def __init__(self,nstore,nfam,nkind,nfeature,ncalendar):
        super().__init__()
        self.store=nn.Embedding(nstore,12)
        self.weekday=nn.Embedding(7,6)
        self.month=nn.Embedding(12,4)
        self.kind=nn.Embedding(nkind,4)
        self.family=nn.Embedding(nfam,12)
        self.series=nn.Embedding(nstore*nfam,6)
        self.nfam=nfam
        self.head_by_family=nn.Embedding(nfam,48)
        nn.init.zeros_(self.head_by_family.weight)
        self.linear=nn.Linear(nfeature,1)
        self.register_buffer('family_id',torch.arange(nfam))
        self.local=nn.Sequential(nn.Linear(nfeature+18,64),nn.SiLU(),nn.Linear(64,48))
        self.store_signals=nn.Linear(nfam*4,36)
        self.context=nn.Sequential(nn.Linear(ncalendar+26+36,64),nn.SiLU(),nn.Linear(64,48))
        self.hidden=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,72),nn.SiLU(),nn.Dropout(.05),nn.Linear(72,48))
        self.output=nn.Sequential(nn.Linear(48,48),nn.SiLU(),nn.Linear(48,1))

    def forward(self,x,cal,cat):
        emb=self.family(self.family_id).expand(len(x),-1,-1)
        series = self.series(cat[:,0,None]*self.nfam + self.family_id)
        local=self.local(torch.cat((x,emb,series),-1))
        # 联合输入所有品类的近期水平、周差和促销。
        storewide=self.store_signals(x[:,:,[0,1,10,13]].flatten(1))
        features=torch.cat((cal,self.store(cat[:,0]),self.weekday(cat[:,1]),
                            self.month(cat[:,2]),self.kind(cat[:,3]),storewide),dim=1)
        h=local+self.context(features).unsqueeze(1)
        state = h+self.hidden(h)
        specific = (state*self.head_by_family(self.family_id)).sum(-1)
        # 线性、共享及品类分支从随机初始化开始联合训练。
        # 输出不叠加额外统计预测。
        return self.linear(x).squeeze(-1) + self.output(state).squeeze(-1) + specific

def fit(panel,data_dir,cutoff,steps=3800,samples=90000,seed=715):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    hist=StoreHistory(panel,data_dir,cutoff)
    x,cal,ids,target,valid=hist.sampled_training(rng,samples)
    test=hist.test_features()
    model=StoreContextNet(hist.nstore,hist.nfam,int(hist.store_kind.max())+1,x.shape[2],cal.shape[1])
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.004)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00011)
    for _ in range(steps):
        batch=torch.randint(len(x),(80,))
        y=model(x[batch],cal[batch],ids[batch])
        loss=((y-target[batch]).square()*valid[batch]).sum()/valid[batch].sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),3)
        optimizer.step()
        scheduler.step()
    model.eval()
    with torch.inference_mode():
        logs=torch.cat([model(*(v[i:i+96] for v in test)) for i in range(0,len(test[0]),96)])
        pred=torch.expm1(logs.clamp_min(0)).numpy().reshape(panel.horizon,-1)
    return pred,sum(p.numel() for p in model.parameters())

def predict_store(panel, data_dir, cutoff, steps=3800, samples=90000, seed=715, threads=2):
    """按固定配置重新训练并按比赛面板顺序输出。"""
    torch.set_num_threads(threads)
    pred, _ = fit(panel, Path(data_dir), cutoff, steps, samples, seed)
    return pred