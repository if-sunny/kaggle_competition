"""分别估计售出概率与售出时的销量，支持按促销强度匹配历史样本。"""

import argparse

import json

import time

from pathlib import Path

import numpy as np

import torch

from torch import nn

from torch.nn import functional as F

from deep_store import StoreHistory, cumulative

from forecast import load_panel, write_submission

from promotion_schedule import checked_panel

class RetailHistory(StoreHistory):
    def __init__(self,panel,directory,cutoff,matched=False):
        super().__init__(panel,directory,cutoff)
        pos=self.log>0
        self.positive={step:cumulative(pos,step) for step in (1,7)}
        self.pos_stores=cumulative(pos.sum(axis=1))
        self.pos_units=cumulative(self.log.sum(axis=1))
        self.store_open=cumulative(self.opened.sum(axis=1))
        self.schedule_rolling=cumulative(self.schedule)
        self.matched=matched
        if matched:
            # 按促销强度分箱构造统计特征。
            # 由双分支网络学习如何结合其余历史。
            cuts=np.log1p([.5,1.5,3.5,7.5,15.5,31.5,63.5])
            self.bins=np.digitize(self.schedule,cuts).astype('uint8')
            self.count_in_bin=[]
            self.sales_in_bin=[]
            self.positive_in_bin=[]
            for group in range(len(cuts)+1):
                include=(self.bins[:cutoff]==group)&self.valid
                self.count_in_bin.append(cumulative(include))
                self.sales_in_bin.append(cumulative(self.log*include))
                self.positive_in_bin.append(cumulative(pos*include))
        self.big=panel.families.tolist()
        staple=('BEVERAGES','GROCERY I','PRODUCE','DAIRY','CLEANING','BREAD/BAKERY','PERSONAL CARE','MEATS')
        self.staple=np.array([self.big.index(k) for k in staple])

    def features(self,origin,target,store):
        x,cal,cat=super().features(origin,target,store)
        w_end=origin+(target-origin)%7
        v=[]
        for end,n,step in ((origin,7,1),(origin,28,1),(origin,91,1),(w_end,8,7)):
            count=self.positive[step][end,store]-self.positive[step][end-n*step,store]
            total=self.sales_totals[step][end,store]-self.sales_totals[step][end-n*step,store]
            opened=self.counts[step][end,store]-self.counts[step][end-n*step,store]
            v.extend((count/np.maximum(opened,1),total/np.maximum(count,1)))
        for mid in (target-364,target-728):
            end=np.maximum(mid+8,0)
            start=np.maximum(mid-7,0)
            c=self.positive[1][end,store]-self.positive[1][start,store]
            n=self.counts[1][end,store]-self.counts[1][start,store]
            sales=self.sales_totals[1][end,store]-self.sales_totals[1][start,store]
            v.extend((c/np.maximum(n,1),sales/np.maximum(c,1)))
        for offset in (-7,-3,-1,1,3,7):
            # 未来日期必须在已知促销排期内。
            ix=np.minimum(np.maximum(target+offset,0),origin+self.horizon-1)
            v.append(self.schedule[ix,store]-self.schedule[target,store])
        for width in (4,14,28):
            end=np.minimum(target+1+width//2,origin+self.horizon)
            total=self.schedule_rolling[end,store]-self.schedule_rolling[end-width,store]
            v.append(total/width-self.schedule[target,store])
        # 与过去四个同星期日期比较促销强度。
        weeks=w_end[:,None]-np.arange(1,5)*7
        same=self.schedule[weeks,store[:,None]]
        v.extend((same.mean(axis=1)-self.schedule[target,store],same.std(axis=1)))
        for width in (7,28):
            zn=self.store_open[origin]-self.store_open[origin-width]
            count=self.pos_stores[origin]-self.pos_stores[origin-width]
            amount=self.pos_units[origin]-self.pos_units[origin-width]
            v.extend((count/np.maximum(1,zn[:,None]),amount/np.maximum(1,count)))
        if self.matched:
            bins=self.bins[target,store]
            for days in (42,182):
                shape=bins.shape
                n=np.zeros(shape,'float32');m=np.zeros_like(n);a=np.zeros_like(n)
                hi=np.zeros_like(n);lo=np.zeros_like(n)
                for k in range(len(self.count_in_bin)):
                    def diff(totals):
                        z=totals[k]
                        return z[origin,store]-z[np.maximum(0,origin-days),store]
                    nk=diff(self.count_in_bin)
                    n+=nk*(bins==k)
                    m+=diff(self.sales_in_bin)*(bins==k)
                    a+=diff(self.positive_in_bin)*(bins==k)
                    hi+=nk*(bins<k)
                    lo+=nk*(bins>k)
                v.extend((n/days,a/(n+1),m/(a+1),m/(n+1)-x[:,:,0],(hi-lo)/days))
        return np.concatenate((x,np.stack(v,-1)),axis=-1).astype('float32'),cal,cat

class SaleOccurrenceNet(nn.Module):
    """将期望对数销量拆为有销量概率与条件均值的乘积。"""
    def __init__(self,hist,nfeat,ncal):
        super().__init__()
        f,s=hist.nfam,hist.nstore
        self.register_buffer('family_ids',torch.arange(f))
        self.register_buffer('staple',torch.from_numpy(hist.staple))
        self.families=nn.Embedding(f,16)
        self.series=nn.Embedding(s*f,6)
        self.store=nn.Embedding(s,12)
        self.weekday=nn.Embedding(7,6)
        self.month=nn.Embedding(12,4)
        self.store_kind=nn.Embedding(int(hist.store_kind.max()+1),4)
        self.family_read=nn.Parameter(torch.zeros(f,2,48))
        self.context=nn.Sequential(nn.Linear(ncal+12+6+4+4+4*f,80),nn.SiLU(),nn.Linear(80,48))
        self.traffic=nn.Linear(48,1)
        self.local=nn.Sequential(nn.Linear(nfeat+22,80),nn.SiLU(),nn.Linear(80,48))
        self.layer=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,80),nn.SiLU(),nn.Dropout(.04),nn.Linear(80,48))
        self.head=nn.Sequential(nn.Linear(49,48),nn.SiLU(),nn.Linear(48,2))
        self.skip=nn.Linear(nfeat,2)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.bias.zero_()
            self.skip.weight[1,0]=1.

    def forward(self,x,calendar,ids):
        n,f=x.shape[:2]
        sel=x[:,:,[0,1,10,13]].flatten(1)
        joint=self.context(torch.cat((calendar,self.store(ids[:,0]),self.weekday(ids[:,1]),
                                      self.month(ids[:,2]),self.store_kind(ids[:,3]),sel),dim=-1))
        traffic=self.traffic(joint).squeeze(-1)
        f_emb=self.families(self.family_ids).expand(n,-1,-1)
        s_emb=self.series(f*ids[:,0,None]+self.family_ids)
        h=self.local(torch.cat((x,f_emb,s_emb),-1))+joint[:,None,:]
        h=h+self.layer(h)
        z=self.skip(x)+self.head(torch.cat((h,traffic[:,None,None].expand(-1,f,1)),-1))
        z=z+torch.einsum('bfh,fkh->bfk',h,self.family_read)
        return z[:,:,0],F.softplus(z[:,:,1]),traffic

def predict_hurdle(panel,directory,cutoff,steps=4200,samples=90000,seed=411,
                   adjust_schedule=True,threads=2,matched=False):
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng=np.random.default_rng(seed)
    if adjust_schedule:
        panel,_=checked_panel(panel,cutoff)
    hist=RetailHistory(panel,Path(directory),cutoff,matched)
    x,cal,ids,sales_target,valid=hist.sampled_training(rng,samples)
    batch_test=hist.test_features()
    net=SaleOccurrenceNet(hist,x.shape[-1],cal.shape[-1])
    opt=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.005)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=.0001)
    for _ in range(steps):
        row=torch.randint(len(x),(80,))
        batch_features=x[row]; batch_sales=sales_target[row]; valid_mask=valid[row]
        incidence=(batch_sales>0).float()
        sale_logit,positive,traffic=net(batch_features,cal[row],ids[row])
        pred=torch.sigmoid(sale_logit)*positive
        traffic_target=(batch_sales[:,net.staple]-batch_features[:,net.staple,0]).mean(-1)
        fit=((pred-batch_sales).square()*valid_mask).sum()/valid_mask.sum()
        occurrence=(F.binary_cross_entropy_with_logits(sale_logit,incidence,reduction='none')*valid_mask).sum()/valid_mask.sum()
        sale=((positive-batch_sales).square()*incidence).sum()/incidence.sum().clamp_min(1)
        loss=fit+.22*occurrence+.14*sale+.12*(traffic-traffic_target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),3)
        opt.step()
        sch.step()
    net.eval()
    pred=[]
    with torch.inference_mode():
        for i in range(0,len(batch_test[0]),96):
            occ,pos,_=net(*(v[i:i+96] for v in batch_test))
            pred.append(torch.sigmoid(occ)*pos)
    return torch.expm1(torch.cat(pred).clamp(0,18)).numpy().reshape(panel.horizon,-1)