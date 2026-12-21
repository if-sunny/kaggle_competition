"""在同一品类的门店之间传递信息，学习不同历史窗口的组合权重。"""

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

class FamilyGraphHistory:
    def __init__(self,panel,data_dir,cutoff,adaptive=False):
        self.cutoff=cutoff
        self.nstore,self.nfam=len(panel.stores),len(panel.families)
        self.h=panel.horizon
        sales=panel.sales[:cutoff].reshape(cutoff,self.nstore,self.nfam)
        valid=np.isfinite(sales)&(np.nansum(sales,axis=-1)>0)[:,:,None]
        self.valid=valid.transpose(0,2,1)
        self.unit=np.where(self.valid,np.log1p(sales.transpose(0,2,1)),0)
        self.promo=np.log1p(panel.promos[:cutoff+self.h].reshape(-1,self.nstore,self.nfam)).transpose(0,2,1)
        self.chain=self.promo.mean(-1)
        self.std=self.promo.std(-1).mean(-1)
        self.high=np.quantile(self.promo,.9,axis=2).astype('float32')
        self.sums={}
        vals={'unit':self.unit,'observed':self.valid,'pos':self.unit>0,'square':self.unit**2,
              'promo':self.promo[:cutoff]*self.valid,'promoted':(self.promo[:cutoff]>0)*self.valid,
              'onpromo':self.unit*(self.promo[:cutoff]>0)}
        self.adaptive=adaptive
        if adaptive:
            vals['sales_promo']=self.unit*self.promo[:cutoff]
            vals['promo_square']=self.promo[:cutoff]**2*self.valid
        for key,values in vals.items():
            for stride in ([1,7] if key in ('unit','observed','pos','promo') else [1]):
                dst=np.zeros((cutoff+stride,self.nfam,self.nstore),dtype='float32')
                for off in range(stride):
                    np.cumsum(values[off::stride],axis=0,dtype=np.float32,out=dst[stride+off::stride])
                self.sums[key,stride]=dst
        self.calendar,self.holiday=_known_calendar(panel,data_dir)
        dt=pd.DatetimeIndex(panel.dates)
        self.dow=dt.weekday.to_numpy()
        cyc=(dt.dayofyear.to_numpy()[:,None]-np.arange(0,365,10)+182)%365-182
        self.cal=np.column_stack([self.calendar,np.exp(-.5*(cyc/10)**2),np.eye(7)[self.dow],
                                  np.eye(31)[dt.day.to_numpy()-1]]).astype('float32')
        store=pd.read_csv(data_dir/'stores.csv').set_index('store_nbr').loc[panel.stores]
        self.meta=np.column_stack([pd.get_dummies(store[c]).to_numpy() for c in ('state','type','cluster')]).astype('float32')
        self.state=pd.factorize(store.state)[0]
        basket=['BEVERAGES','BREAD/BAKERY','CLEANING','DAIRY','DELI','EGGS','FROZEN FOODS',
                'GROCERY I','HOME CARE','MEATS','PERSONAL CARE','POULTRY','PRODUCE','SCHOOL AND OFFICE SUPPLIES']
        self.basket=np.array([list(panel.families).index(k) for k in basket])

    def features(self,target,origin,fam,damage=None):
        def total(key,end,n,stride=1):
            end=end.clip(min=0)
            start=np.maximum(end-n*stride,end%stride)
            ptr=self.sums[key,stride]
            return ptr[end,fam]-ptr[start,fam]
        def average(key,end,n,stride=1):
            return total(key,end,n,stride)/total('observed',end,n,stride).clip(min=1)
        week=origin+(target-origin)%7
        mu=average('unit',origin,28)
        pos=average('pos',origin,28)
        x=[mu,pos]
        for n in (3,7,14,56,91,182,365):
            x.extend([average('unit',origin,n)-mu,average('pos',origin,n)-pos])
        for n in (2,4,8,13,26):
            x.extend([average('unit',week,n,7)-mu,average('pos',week,n,7)-pos])
        for n in (28,91):
            pcount=total('promoted',origin,n)
            x.extend([np.sqrt(np.maximum(0,average('square',origin,n)-average('unit',origin,n)**2)),
                      (total('onpromo',origin,n)+4*mu)/(pcount+4)-mu,
                      pcount/total('observed',origin,n).clip(min=1)])
        for lag in (364,728):
            previous=average('unit',origin-lag,28)
            for width in (7,21,49):
                prev=average('unit',target-lag+width//2+1,width)
                x.extend([prev-mu,prev-previous])
        p=self.promo[target,fam]
        b=self.promo[target[:,None],self.basket].transpose(0,2,1)
        chain=self.chain[target,fam]
        spread=self.std[target]
        if damage is not None:
            p=np.where(damage[:,None],self.high[target,fam,None],p)
            b=np.where(damage[:,None,None],self.high[target[:,None],self.basket][:,None,:],b)
            chain=np.where(damage,self.high[target,fam],chain)
            spread=np.where(damage,0,spread)
        past=np.stack([self.promo[target-7*k,fam] for k in range(1,5)],axis=-1)
        x.extend([p,p-chain[:,None], p-average('promo',origin,28), average('promo',origin,28),
                  p-np.median(past,axis=-1),
                  self.promo[target-1,fam]-p,self.promo[np.minimum(origin+self.h-1,target+1),fam]-p,
                  total('observed',origin,28)/28])
        if self.adaptive:
            for n in (56,182):
                promo_mu=average('promo',origin,n)
                variance=np.maximum(0,average('promo_square',origin,n)-promo_mu**2)
                covariance=average('sales_promo',origin,n)-average('unit',origin,n)*promo_mu
                x.extend([promo_mu,np.sqrt(variance),covariance])
            for days in (7,14,28,56):
                age=target[:,None]-np.arange(1,days//7+1)*7
                # 目标日期只读取促销排期。
                weekly_promo=self.promo[age,fam[:,None]].mean(axis=1)
                x.append(weekly_promo-p)
            for width in (7,21,49):
                school_phase=average('unit',target-364+width//2+1,width)-average('unit',origin-364,28)
                recent=average('unit',origin,7)-mu
                x.append(school_phase-recent)
        nums=np.concatenate([np.stack(x,-1),b,self.holiday[target]],-1)
        cal=np.column_stack([self.cal[target],(target-origin)/self.h,spread,self.chain[target].mean(1)])
        return nums.astype('float32'),cal.astype('float32'),fam

    def training(self,rng,samples):
        # 每个训练样本的销量前缀都排除起点。
        lows=np.where(rng.random(samples)<.5,max(400,self.cutoff-290),max(400,self.cutoff-1030))
        target=rng.integers(lows,self.cutoff)
        origin=target-rng.integers(self.h,size=samples)
        fam=rng.integers(self.nfam,size=samples)
        arrays=[]
        for j in range(0,samples,256):
            sl=slice(j,j+256)
            batch=self.features(target[sl],origin[sl],fam[sl],rng.random(len(fam[sl]))<.05)
            if not arrays:
                arrays=[np.empty((samples,*v.shape[1:]),dtype=('float16' if v.dtype==np.float32 else v.dtype))
                        for v in batch]
            for array,v in zip(arrays,batch):
                array[sl]=v
        return [torch.from_numpy(v) for v in (*arrays,self.unit[target,fam],self.valid[target,fam])]

class CategoryRetrievalGraph(nn.Module):
    def __init__(self,nx,ncal,meta,nfam,adaptive=False):
        super().__init__()
        ns=len(meta)
        self.register_buffer('meta',torch.from_numpy(meta))
        self.store=nn.Parameter(torch.randn(ns,12)*.3)
        self.family=nn.Embedding(nfam,16)
        self.sf=nn.Parameter(torch.randn(nfam,ns,6)*.15)
        self.clock=nn.Sequential(nn.Linear(ncal+16,48),nn.SiLU(),nn.Linear(48,32))
        self.local=nn.Sequential(nn.Linear(nx+meta.shape[-1]+12+6+16,80),nn.SiLU(),nn.Linear(80,56))
        self.q=nn.Linear(56,24)
        self.k=nn.Linear(56,24)
        self.v=nn.Linear(56,48)
        self.pair=nn.Parameter(torch.zeros(4,ns,ns))
        self.hidden=nn.Sequential(nn.Linear(56+48+32,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.06),
                                  nn.Linear(96,56),nn.SiLU())
        self.family_head=nn.Embedding(nfam,56*3)
        nn.init.zeros_(self.family_head.weight)
        self.head=nn.Linear(56,3)
        self.linear=nn.Linear(nx,2)

        self.adaptive=adaptive
        if adaptive:
            self.selector=nn.Linear(56,10)
            nn.init.zeros_(self.selector.weight)
            nn.init.zeros_(self.selector.bias)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)

    def forward(self,x,cal,fam):
        b,ns,_=x.shape
        x=x.float()
        cal=cal.float()
        f=self.family(fam)
        shared=self.clock(torch.cat([cal,f],-1))
        st=torch.cat([self.meta,self.store],-1).expand(b,-1,-1)
        h=self.local(torch.cat([x,st,self.sf[fam],f[:,None].expand(-1,ns,-1)],-1))
        q=self.q(h).reshape(b,ns,4,6).transpose(1,2)
        k=self.k(h).reshape(b,ns,4,6).permute(0,2,3,1)
        v=self.v(h).reshape(b,ns,4,12).transpose(1,2)
        scores=(q @ k)/6**.5 + self.pair
        neighbors=(scores.softmax(-1) @ v).transpose(1,2).reshape(b,ns,48)
        h=self.hidden(torch.cat([h,neighbors,shared[:,None].expand(-1,ns,-1)],-1))
        heads=self.head(h)+torch.einsum('bsh,bhk->bsk',h,self.family_head(fam).reshape(b,56,3))
        # 对零销量单独建模，其余使用对数销量分布。
        linear=self.linear(x)
        probability=heads[:,:,0]+linear[:,:,0]
        magnitude=heads[:,:,1]+linear[:,:,1]
        if self.adaptive:
            # 图状态决定各候选项权重。
            # 候选项均来自预测起点前的样本均值。
            # 网络学习平滑窗口及销售概率和规模的偏移。
            sel=self.selector(h).reshape(b,ns,2,5).softmax(-1)
            valid_logs=x[:,:,[0]]+x[:,:,[4,8,16,18,22]]
            rates=x[:,:,[1]]+x[:,:,[5,9,17,19,23]]
            level=(sel[:,:,0]*valid_logs).sum(-1)
            rate=(sel[:,:,1]*rates).sum(-1).clamp(.025,.975)
            probability=probability+torch.logit(rate)
            magnitude=magnitude+level/rate.clamp_min(.08)
        estimate=torch.sigmoid(probability)*magnitude+heads[:,:,2]
        return estimate,probability,magnitude

def predict_family_graph(panel,data_dir,cutoff,seed=721,steps=3500,samples=40000,batch_size=44,adaptive=False):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    hist=FamilyGraphHistory(panel,data_dir,cutoff,adaptive)
    x,cal,fam,labels,valid=hist.training(rng,samples)
    model=CategoryRetrievalGraph(x.shape[-1],cal.shape[-1],hist.meta,hist.nfam,adaptive)
    opt=torch.optim.AdamW(model.parameters(),lr=.0016,weight_decay=.008)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00010)
    for step in range(steps):
        idx=torch.randint(len(fam),(batch_size,))
        pred,logit,positive=model(x[idx],cal[idx],fam[idx])
        y=labels[idx]
        active=(y>0).float()
        ce=nn.functional.binary_cross_entropy_with_logits(logit,active,reduction='none')
        err=(pred-y).square()+.09*ce+.09*(positive-y).square()*active
        loss=(err*valid[idx]).sum()/valid[idx].sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step()
        sched.step()
    day=np.repeat(np.arange(cutoff,cutoff+hist.h),hist.nfam)
    f=np.tile(np.arange(hist.nfam),hist.h)
    raw=hist.features(day,np.full_like(day,cutoff),f)
    model.eval()
    with torch.inference_mode():
        pred=np.concatenate([model(*(torch.from_numpy(t[i:i+32]) for t in raw))[0].numpy()
                             for i in range(0,len(day),32)])
    return np.expm1(pred.clip(0,16)).reshape(hist.h,hist.nfam,hist.nstore).transpose(0,2,1).reshape(hist.h,-1)