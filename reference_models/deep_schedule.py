"""根据相邻日期和同类门店的排期估计异常日期的促销商品数。"""

from dataclasses import replace

import numpy as np

import pandas as pd

import torch

from torch import nn

from promotion_schedule import unusual_schedule

class SchedulePredictor(nn.Module):
    def __init__(self,nfeatures,stores,families):
        super().__init__()
        self.store = nn.Embedding(stores,6)
        self.family = nn.Embedding(families,8)
        self.weekday = nn.Embedding(7,4)
        self.net = nn.Sequential(nn.Linear(nfeatures+18,64),nn.SiLU(),nn.Linear(64,48),
                                 nn.SiLU(),nn.Linear(48,1))

    def forward(self,x,store,family,weekday):
        h=torch.cat((x,self.store(store),self.family(family),self.weekday(weekday)),dim=1)
        return self.net(h).squeeze(-1)

class HistoricalSchedules:
    def __init__(self,panel,data_dir,cutoff):
        self.cutoff=cutoff
        self.h=panel.horizon
        self.ns=len(panel.stores)
        self.nf=len(panel.families)
        raw=panel.promos[:cutoff+self.h].reshape(-1,self.ns,self.nf)
        self.log=np.log1p(raw)
        stores=pd.read_csv(data_dir/"stores.csv").set_index("store_nbr").loc[panel.stores]
        self.kind=pd.Categorical(stores.type).codes.astype(int)
        self.dow=pd.DatetimeIndex(panel.dates).dayofweek.to_numpy()
        self.peers=np.stack([self.log[:,self.kind==g].sum(axis=1) for g in np.unique(self.kind)],axis=1)
        self.kind_count=np.bincount(self.kind)
        self.chain=self.log.sum(axis=1)
        self.active=np.sum(raw,axis=2)>0

    def features(self,t,s,f,end,whole):
        # 目标日特征排除被遮蔽门店。
        # 全链异常时禁用所有门店当天的促销信息。
        lag=[]
        for offset in (-28,-21,-14,-7,7,14,-2,-1,1,2):
            d=t+offset
            known=(d<end)&(d>=0)
            d=np.clip(d,0,len(self.log)-1)
            lag.extend([np.where(known,self.log[d,s,f],0),known])
        local=self.log[t,s,f]
        near=(self.peers[t,self.kind[s],f]-local)/np.maximum(1,self.kind_count[self.kind[s]]-1)
        chain=(self.chain[t,f]-local)/(self.ns-1)
        x=np.column_stack([*lag,whole,np.where(whole,0,near),np.where(whole,0,chain),
                           (end-1-t)/self.h, np.sin(2*np.pi*t/365.25),np.cos(2*np.pi*t/365.25)])
        return torch.from_numpy(x.astype(np.float32)),*[torch.as_tensor(v,dtype=torch.long) for v in (s,f,self.dow[t])]

    def train(self,seed=923,steps=1100):
        rng=np.random.default_rng(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(2)
        n=320000
        t=rng.integers(max(56,self.cutoff-600),self.cutoff,n)
        s=rng.integers(self.ns,size=n)
        f=rng.integers(self.nf,size=n)
        end=np.minimum(self.cutoff,t+self.h-rng.integers(self.h,size=n))
        keep=self.active[t,s]
        t,s,f,end=[v[keep] for v in (t,s,f,end)]
        x=self.features(t,s,f,end,rng.random(len(t))<.5)
        y=torch.from_numpy(self.log[t,s,f])
        model=SchedulePredictor(x[0].shape[1],self.ns,self.nf)
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.009)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00015)
        for _ in range(steps):
            inds=torch.randint(len(y),(768,))
            pred=model(*(v[inds] for v in x))
            loss=(pred-y[inds]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        return model.eval()

    def reconstruct(self,model,day,stores,whole):
        store=np.repeat(stores,self.nf)
        family=np.tile(np.arange(self.nf),len(stores))
        t=np.full_like(store,day)
        x=self.features(t,store,family,np.full_like(t,self.cutoff+self.h),np.full(len(t),whole))
        with torch.inference_mode():
            log_counts = model(*x).clamp(0,9).numpy().reshape(len(stores),self.nf)
            # 促销商品数须为整数，保留真实零值。
            return np.rint(np.expm1(log_counts)).astype(np.float32)

def isolated_blanks(raw,day,end):
    # 孤立缺失要求前后两天均有促销。
    # 同时当天大部分其他门店有排期。
    if day<1 or day+1>=end:
        return np.array([],dtype=int)
    active=raw[day-1:day+2].sum(axis=2)>0
    if (~active[1]).sum()>4:
        return np.array([],dtype=int)
    return np.flatnonzero(active[0]&~active[1]&active[2])

def neural_schedule(panel,data_dir,cutoff,model=None):
    raw=panel.promos[:cutoff+panel.horizon].reshape(-1,len(panel.stores),len(panel.families))
    jobs=[]
    for day in range(cutoff,len(raw)):
        whole=unusual_schedule(raw,day)
        stores=np.arange(len(panel.stores)) if whole else isolated_blanks(raw,day,len(raw))
        if len(stores):
            jobs.append((day,stores,whole))
    if not jobs:
        return panel,[]
    hist=HistoricalSchedules(panel,data_dir,cutoff)
    if model is None:
        model=hist.train()
    adjusted=panel.promos.copy()
    grid=adjusted.reshape(-1,len(panel.stores),len(panel.families))
    record=[]
    for day,stores,whole in jobs:
        grid[day,stores]=hist.reconstruct(model,day,stores,whole)
        record.append(dict(date=str(panel.dates[day]),stores=panel.stores[stores].tolist(),whole_day=bool(whole)))
    return replace(panel,promos=adjusted),record