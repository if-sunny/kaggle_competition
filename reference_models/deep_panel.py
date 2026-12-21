"""联合估计门店客流、品类季节性和促销对销量的影响。"""

import argparse

import json

import time

from pathlib import Path

import numpy as np

import pandas as pd

import torch

from torch import nn

from forecast import load_panel, write_submission

from neural_improved import _known_calendar

from promotion_schedule import checked_panel

def network(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
                         nn.SiLU(), nn.Linear(hidden, outputs))

def tensor(array):
    return torch.as_tensor(np.ascontiguousarray(array))

def prepare(panel, directory, cutoff, span, spacing, adjust_schedule, adaptive):
    if adjust_schedule:
        panel, flags = checked_panel(panel, cutoff)
    else:
        flags = []
    nstore, nfamily = len(panel.stores), len(panel.families)
    start = max(0, cutoff-span)
    end = cutoff+panel.horizon
    raw = panel.sales[start:cutoff].reshape(-1, nstore, nfamily)
    keep = np.isfinite(raw) & (np.nansum(raw, axis=2, keepdims=True) > 0)
    logs = np.where(keep, np.log1p(raw), 0).astype('float32')
    info = pd.read_csv(directory/'stores.csv').set_index('store_nbr').loc[panel.stores]
    kind = pd.Categorical(info.type).codes
    state = pd.Categorical(info.state).codes
    cluster = pd.Categorical(info.cluster).codes
    calendar, holidays = _known_calendar(panel, directory)
    dates = pd.DatetimeIndex(panel.dates[start:end])
    theta = 2*np.pi*dates.dayofyear.to_numpy()/365.25
    day = dates.day.to_numpy()
    month_length = dates.days_in_month.to_numpy()
    semi_phase = np.where(day < 16, (day-1)/15, (day-16)/(month_length-15))
    calendar = np.column_stack([calendar[start:end], *[f(k*theta)
                                for k in (3, 4, 6, 9, 12) for f in (np.cos, np.sin)],
                                *[f(k*2*np.pi*semi_phase) for k in (1, 2, 3)
                                  for f in (np.cos,np.sin)]]).astype('float32')
    h = holidays[start:end]
    common = np.concatenate((np.broadcast_to(calendar[:,None], (len(dates), nstore, calendar.shape[-1])), h), axis=-1)
    promo = np.log1p(panel.promos[start:end].reshape(-1,nstore,nfamily))
    same = np.empty_like(promo)
    for group in np.unique(kind):
        idx = kind == group
        same[:,idx] = promo[:,idx].mean(axis=1,keepdims=True)
    prep = np.stack((promo, np.broadcast_to(promo.mean(axis=1,keepdims=True),promo.shape),
                     same, np.broadcast_to(promo.mean(axis=2,keepdims=True),promo.shape)), axis=-1)
    # 相邻日的促销数量与推理时保持一致。
    # 七日均值仅回看过去，避免预测窗口末端截断。
    for age in (7,28):
        hist = np.concatenate([promo[:1].repeat(age,0),promo]).cumsum(axis=0,dtype='float64')
        trailing = ((hist[age:]-hist[:-age])/age).astype('float32')
        prep = np.concatenate((prep, trailing[:,:,:,None]),axis=-1)
    # 最后一个节点距截止日期半个间隔，其水平延伸至预测期。
    train_days = len(logs)
    last = train_days - 1 - spacing//2
    knots = np.arange(last,-1,-spacing)[::-1].copy()
    positions = np.interp(np.arange(len(dates)),knots,np.arange(len(knots)))
    # 仅用训练期营业日初始化局部水平。
    init = []
    for knot in knots:
        part = slice(max(0,knot-spacing),min(train_days,knot+spacing+1))
        init.append(logs[part].sum(0)/keep[part].sum(0).clip(min=1))
    valid_store = keep.any(2)
    t,s=np.where(valid_store)
    age=train_days-1-t
    weights=(.15+.85*np.exp2(-age/110)).astype('float64')
    weights/=weights.sum()
    arrays=dict(promo=tensor(prep), common=tensor(common), dow=tensor(dates.dayofweek.to_numpy()),
                position=tensor(positions.astype('float32')), kind=tensor(kind.astype(int)),
                state=tensor(state.astype(int)), cluster=tensor(cluster.astype(int)), logs=tensor(logs),
                valid=tensor(keep), init=tensor(np.stack(init).astype('float32')))
    if adaptive:
        # 使用预测起点前的跨年和跨店信息。
        history=panel.sales[:cutoff].reshape(-1,nstore,nfamily)
        obs=np.isfinite(history) & (np.nansum(history,axis=-1,keepdims=True)>0)
        values=np.where(obs,np.log1p(history),0)
        def prefix(value, stride=1):
            result=np.zeros((len(value)+stride,*value.shape[1:]),dtype='float32')
            for offset in range(stride):
                np.cumsum(value[offset::stride],axis=0,out=result[stride+offset::stride])
            return tensor(result)
        arrays.update(base_start=start,sums=prefix(values),counts=prefix(obs),
                      sums7=prefix(values,7),counts7=prefix(obs,7),sq=prefix(values**2))
        # 按省份和门店类型汇总需求。
        # 兼顾不同地区的入学时间和新店冷启动。
        for label,codes in [('region',state),('format',kind)]:
            sums=np.stack([values[:,codes==j].sum(1) for j in np.unique(codes)],axis=1)
            counts=np.stack([obs[:,codes==j].sum(1) for j in np.unique(codes)],axis=1)
            arrays[label+'_sums']=prefix(sums)
            arrays[label+'_counts']=prefix(counts)
    return arrays,t,s,weights,flags

class SeasonalFactorNet(nn.Module):
    def __init__(self, data, adaptive=False):
        super().__init__()
        self.data = data
        self.adaptive = adaptive
        init = data['init']
        nknots, nstore, nfamily = init.shape
        self.nfamily=nfamily
        self.level=nn.Parameter(init.clone())
        self.register_buffer('level_init',init.clone())
        self.week=nn.Parameter(torch.zeros(nstore,7,nfamily))
        self.week_store = nn.Parameter(torch.zeros(nstore,7))
        self.store=nn.Embedding(nstore,12)
        self.kind=nn.Embedding(int(data['kind'].max())+1,5)
        self.cluster=nn.Embedding(int(data['cluster'].max())+1,6)
        self.state=nn.Embedding(int(data['state'].max())+1,6)
        self.weekday=nn.Embedding(7,5)
        self.loading=nn.Parameter(torch.zeros(nstore,nfamily,5))
        self.family_loading=nn.Parameter(torch.zeros(nfamily,5))
        self.store_network=network(12+5+6+6+5+data['common'].shape[-1]+nfamily*2,72,5)
        self.family_network=network(5+6+6+5+data['common'].shape[-1]+nfamily,80,nfamily)
        self.family=nn.Embedding(nfamily,10)
        self.promo_network=network(10+6+5+1+2,40,1)
        self.promo_slopes=nn.Parameter(torch.zeros(nstore,nfamily,3))
        self.family_promo=nn.Parameter(torch.zeros(nfamily,3))
        self.register_buffer('families',torch.arange(nfamily))
        if adaptive:
            self.adjustment=network(19+10+6+1,64,1)
            self.direct=nn.Parameter(torch.zeros(nfamily,19))

    def measurements(self,t,s,lag,level):
        d=self.data
        end=t+d['base_start']-lag
        day=t+d['base_start']
        def mean(end,width,key='sums',count='counts',idx=s,stride=1):
            begin=torch.maximum(end-width*stride,end%stride)
            n=(d[count][end,idx]-d[count][begin,idx]).clamp_min(1)
            return (d[key][end,idx]-d[key][begin,idx])/n
        daily={w:mean(end,w) for w in (3,7,14,28,56,91)}
        mu=daily[28]
        data=[daily[w]-level for w in (3,7,14,28,56,91)]
        w_end=end+(day-end)%7
        data.extend([mean(w_end,w,'sums7','counts7',stride=7)-level for w in (3,6,12)])
        data.append((mean(end,28,'sq')-mu.square()).clamp_min(0).sqrt())
        yearly=(day-364+8).clamp_min(0)
        previous=(end-364).clamp_min(0)
        data.extend([mean(yearly,15)-mean(previous,w) for w in (14,56)])
        for tag,group in [('region','state'),('format','kind')]:
            def peer(end,w):
                return mean(end,w,tag+'_sums',tag+'_counts',d[group][s])
            peer28=peer(end,28)
            data.extend([peer(end,7)-peer28, peer(yearly,15)-peer(previous,28),
                         peer(yearly,15)-peer(previous,56)])
        data.append((d['counts'][end,s]-d['counts'][(end-28).clamp_min(0),s])/28)
        return torch.stack(data,-1)

    def forward(self,t,s,lag=None):
        d=self.data
        pos=d['position'][t]
        idx=pos.long()
        frac=(pos-idx)[:,None]
        level=(1-frac)*self.level[idx,s]+frac*self.level[(idx+1).clamp_max(len(self.level)-1),s]
        p=d['promo'][t,s]
        cal=d['common'][t,s]
        dow=d['dow'][t]
        kind=self.kind(d['kind'][s])
        loc=torch.cat((kind,self.state(d['state'][s]),self.cluster(d['cluster'][s]),self.weekday(dow),cal),-1)
        traffic=self.store_network(torch.cat((self.store(s),loc,p[:,:,0],p[:,:,0]-p[:,:,2]),-1))
        load=self.loading[s]+self.family_loading
        traffic_term=traffic[:,0,None]+(traffic[:,None,:]*load).sum(-1)
        family_term=self.family_network(torch.cat((loc,p[:,:,1]),-1))
        slopes=self.promo_slopes[s]+self.family_promo
        raw=p[:,:,0]
        linear=(slopes*torch.stack((raw,(raw>0).float(),raw-p[:,:,2]),-1)).sum(-1)
        dow_vec=self.weekday(dow)[:,None,:].expand(-1,self.nfamily,-1)
        pfeat=torch.cat((p,self.family(self.families).expand(len(t),-1,-1),dow_vec,level[:,:,None],
                         (raw-p[:,:,4])[:,:,None],(raw-p[:,:,5])[:,:,None]),-1)
        local=self.promo_network(pfeat).squeeze(-1)
        y=level+self.week[s,dow]+self.week_store[s,dow,None]+traffic_term+family_term+linear+local
        if self.adaptive:
            history=self.measurements(t,s,lag,level)
            inputs=torch.cat((history,p,self.family(self.families).expand(len(t),-1,-1),level[:,:,None]),-1)
            y=y+self.adjustment(inputs).squeeze(-1)+(history*self.direct).sum(-1)
        return y

    def penalty(self):
        # 时间平滑在相邻水平之间共享信息。
        # 其他正则项约束跨店周规律和客流、促销弹性。
        delta=self.level[1:]-self.level[:-1]
        smooth=(delta.square()+.0025).sqrt().mean()
        return (.047*smooth + .009*(self.level-self.level_init).square().mean()
                +.08*self.week.square().mean()+.075*self.promo_slopes.square().mean()
                +.06*self.loading.square().mean())

def predict_panel(panel, data_dir, cutoff, steps=2800, seed=161, span=760,
                  spacing=27, adjust_schedule=True, threads=2, adaptive=False):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    data,t,s,weight,flags=prepare(panel,Path(data_dir),cutoff,span,spacing,adjust_schedule,adaptive)
    mod=SeasonalFactorNet(data,adaptive)
    specific=(mod.level,mod.week,mod.week_store,mod.loading,mod.promo_slopes,mod.family_loading,mod.family_promo)
    ids=set(map(id,specific))
    optim=torch.optim.AdamW([{'params':specific,'lr':.024,'weight_decay':.0002},
                             {'params':[p for p in mod.parameters() if id(p) not in ids],
                              'lr':.0018,'weight_decay':.007}])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=steps,eta_min=.0003)
    batch=128
    for inds in rng.choice(len(t),size=(steps,batch),p=weight):
        tday=tensor(t[inds]); store=tensor(s[inds])
        output=mod(tday,store,torch.randint(0,panel.horizon,(len(tday),)) if adaptive else None)
        valid=data['valid'][tday,store]
        loss=((output-data['logs'][tday,store]).square()*valid).sum()/valid.sum()+mod.penalty()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(mod.parameters(),4)
        optim.step()
        schedule.step()
    mod.eval()
    days=len(data['logs'])
    stores=len(panel.stores)
    t=np.repeat(np.arange(days,days+panel.horizon),stores)
    s=np.tile(np.arange(stores),panel.horizon)
    with torch.inference_mode():
        preds=torch.cat([mod(tensor(t[j:j+128]),tensor(s[j:j+128]),tensor(t[j:j+128]-days))
                         for j in range(0,len(t),128)])
    return np.expm1(preds.clamp(0,18).numpy()).reshape(panel.horizon,-1),flags