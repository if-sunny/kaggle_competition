"""用门店当天是否售出商品近似营业状态，估计预测期内每天的营业概率。"""

import argparse

import json

from pathlib import Path

import numpy as np

import pandas as pd

import torch

from torch import nn

from forecast import load_panel

class OpeningInputs:
    def __init__(self,panel,cut):
        s=len(panel.stores)
        self.cut=cut
        self.h=panel.horizon
        self.nstore=s
        dates=pd.DatetimeIndex(panel.dates[:cut+self.h])
        raw=panel.sales[:cut].reshape(cut,s,-1)
        self.valid=np.isfinite(raw).any(-1)
        self.active=np.nansum(raw,-1)>0
        schedule=panel.promos[:cut+self.h].reshape(cut+self.h,s,-1)
        self.total=schedule.sum(-1)
        self.share=(schedule>0).mean(-1)
        self.chain=(self.total>0).mean(-1)
        weekday=dates.dayofweek.to_numpy()
        self.dates=np.column_stack((np.eye(7)[weekday],(dates.month==1)&(dates.day==1),
                                    (dates.month==12)&(dates.day==25),
                                    (dates.month==12)&(dates.day>=24),dates.day/31)).astype('float32')
        self.open_prefix=np.concatenate([np.zeros((1,s)),np.cumsum(self.active,axis=0)])
        self.schedule_prefix=np.concatenate([np.zeros((1,s)),np.cumsum(self.total>0,axis=0)])

    def features(self,t,s,origin,run_lengths=False):
        if run_lengths:
            # 前后有促销而中间缺一天时可能仍在营业。
            # 连续缺失更可能对应停业。
            # 向前搜索不能超出样本已知的最后日期。
            empty=self.total[t,s]==0
            before=np.zeros_like(t)
            after=np.zeros_like(t)
            left=empty.copy()
            right=empty.copy()
            for offset in range(1,24):
                left=left&(self.total[t-offset,s]==0)
                limit=t+offset<origin+self.h
                right=right&limit&(self.total[np.minimum(t+offset,origin+self.h-1),s]==0)
                before+=left
                after+=right
            cols=[np.log1p(self.total[t,s])/5,self.share[t,s],self.chain[t],
                  np.log1p(before),np.log1p(after),np.log1p(before+after),
                  self.dates[t,7:10],self.schedule_prefix[origin+self.h,s]/(origin+self.h),
                  self.chain[t]*(before+after==0),(t==origin+self.h-1)]
            for k in (1,7,35):
                cols.append((self.open_prefix[origin,s]-self.open_prefix[origin-k,s])/k)
            return np.column_stack(cols).astype('float32')

        cols=[np.log1p(self.total[t,s])/5,self.share[t,s],self.chain[t],self.dates[t],(t-origin)/self.h]
        for delta in (-7,-3,-2,-1,1,2,3,7):
            d=np.minimum(t+delta,origin+self.h-1)
            cols.extend((np.log1p(self.total[d,s])/5,self.chain[d]))
        for k in (1,3,7,16,35,90):
            cols.extend(((self.open_prefix[origin,s]-self.open_prefix[origin-k,s])/k,
                         (self.schedule_prefix[origin,s]-self.schedule_prefix[origin-k,s])/k))
        width=(origin+self.h-t).clip(max=16)
        cols.append((self.schedule_prefix[origin+self.h,s]-self.schedule_prefix[t,s])/width)
        return np.column_stack(cols).astype('float32')

def predict_open_probability(panel,cutoff,seed=2026,steps=720,threads=2,run_lengths=False):
    """返回各日期各门店出现正销量的概率。"""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    data=OpeningInputs(panel,cutoff)
    # 为每个样本抽取一个预测跨度，只有促销可以跨越起点。
    # 所有训练标签均早于截止日期。
    earliest=max(120,cutoff-720)
    targets,stores=np.where(data.valid[earliest:cutoff])
    targets=targets+earliest
    t=np.tile(targets,4); s=np.tile(stores,4)
    origin=t-rng.integers(data.h,size=len(t))
    xx=torch.from_numpy(data.features(t,s,origin,run_lengths))
    yy=torch.from_numpy(data.active[t,s].astype('float32'))
    model=nn.Sequential(nn.Linear(xx.shape[1],32),nn.SiLU(),nn.Linear(32,24),nn.SiLU(),nn.Linear(24,1))
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.012)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=.0002)
    # 分层抽样增加排期缺失样本。
    # 用重要性权重还原原始分布下的营业概率。
    groups=[np.flatnonzero(data.total[t,s]==0),np.flatnonzero(data.total[t,s]>0)]
    freq=np.array([len(group) for group in groups])/len(t)
    if not all(map(len,groups)):
        raise ValueError('Training data must contain both empty and nonempty promotion schedules')
    for _ in range(steps):
        a,b=(rng.choice(group,size=192,replace=True) for group in groups)
        idx=np.r_[a,b]
        logits=model(xx[idx]).squeeze(-1)
        losses=nn.functional.binary_cross_entropy_with_logits(logits,yy[idx],reduction='none')
        loss=freq[0]*losses[:len(a)].mean()+freq[1]*losses[len(a):].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    t=np.repeat(np.arange(cutoff,cutoff+data.h),data.nstore)
    s=np.tile(np.arange(data.nstore),data.h)
    model.eval()
    with torch.inference_mode():
        prob=torch.sigmoid(model(torch.from_numpy(data.features(t,s,np.full_like(t,cutoff),run_lengths)))).numpy()
    return prob.reshape(data.h,data.nstore)