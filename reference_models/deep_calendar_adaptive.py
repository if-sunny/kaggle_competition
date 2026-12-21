"""结合日历预测和近期销售偏差，调整各品类的需求水平。"""

import argparse

import json

from pathlib import Path

import numpy as np

import torch

from torch import nn

from deep_calendar import train_calendar

from forecast import load_panel, write_submission

from neural_improved import _Rolling

class ResidualHistory:
    def __init__(self, net, examples):
        e=examples
        self.examples=e
        nt=e.nt+e.horizon
        day=torch.arange(nt).repeat_interleave(e.ns)
        store=torch.arange(e.ns).repeat(nt)
        outputs=[]
        with torch.inference_mode():
            for d,s in zip(day.split(250),store.split(250)):
                pos=e.knots[d]
                left=pos.long()
                right=(left+1).clamp_max(net.nknots-1)
                level=torch.lerp(net.levels[left,s],net.levels[right,s],pos.remainder(1).unsqueeze(1))
                outputs.append(net(*e.batch(d,s))-level)
        self.effect=torch.cat(outputs).reshape(nt,e.ns,e.nf).numpy()
        y=e.target.numpy().reshape(e.nt,-1)
        v=e.valid.numpy().reshape(y.shape)
        r=np.where(v,y-self.effect[:e.nt].reshape(y.shape),0.)
        self.residual=r.reshape(e.nt,e.ns,e.nf)
        self.sums=_Rolling(r)
        self.squares=_Rolling(r**2)
        self.count=_Rolling(v)
        self.weeks=_Rolling(r,7)
        self.nweeks=_Rolling(v,7)
        self.positives=_Rolling(v&(y>0))
        self.raw=_Rolling(y)
        self.p=e.promo.numpy()[:,:,:,0]
        self.family=np.arange(e.nf)
        self.group=e.store_type.numpy()
        self.peer=[]
        for g in np.unique(self.group):
            ix=self.group==g
            vg=v.reshape(e.nt,e.ns,e.nf)[:,ix].sum(axis=1)
            gmean=self.residual[:,ix].sum(axis=1)/np.maximum(vg,1)
            self.peer.append(_Rolling(gmean))

    def features(self, origin, target, store):
        e=self.examples
        o,t=origin[:,None],target[:,None]
        series=store[:,None]*e.nf+self.family
        def mean(end,length):
            return self.sums.total(end,series,length)/self.count.total(end,series,length).clip(min=1)
        def raw(end,length):
            return self.raw.total(end,series,length)/self.count.total(end,series,length).clip(min=1)
        m=mean(o,35)
        x=[m,self.effect[target,store],raw(o,28)]
        for n in (3,7,14,21,56,91,182,365):
            x.append(mean(o,n)-m)
        aligned=o+(t-o)%7
        for n in (3,7,15,28):
            x.append(self.weeks.total(aligned,series,n)/self.nweeks.total(aligned,series,n).clip(min=1)-m)
        for n in (14,56):
            count=self.count.total(o,series,n).clip(min=1)
            x.extend([np.sqrt(np.maximum(0,self.squares.total(o,series,n)/count-mean(o,n)**2)),
                      self.positives.total(o,series,n)/count])
        for ago in (364,728):
            subset=np.maximum(t-ago+8,0)
            x.extend([mean(subset,15)-m,raw(subset,15),mean(subset,15)-mean(np.maximum(o-ago,0),28)])
        for n in (1,2,3):
            lag=(aligned[:,0]-n*7)
            x.append(self.residual[lag,store]-m)
        # 连续促销可能跨越多天。
        # 辅助日期也只能使用预测期内已知的排期。
        p=self.p[target,store]
        x.extend([p,self.p[target].mean(axis=1),self.p[target-7,store]])
        for offs in ((-3,-2,-1,0,1,2,3),(-14,-7,0,7,14)):
            idx=np.clip(target[:,None]+np.array(offs),0,origin[:,None]+e.horizon-1)
            x.append(self.p[idx,store[:,None]].mean(axis=1))
        group=self.group[store]
        annual=np.zeros_like(m)
        week=np.zeros_like(m)
        for g,prefix in enumerate(self.peer):
            ix=group==g
            idf=self.family[None,:]
            last=np.maximum(t[ix]-364+8,0)
            prev=np.maximum(o[ix]-364,0)
            annual[ix]=prefix.total(last,idf,15)/15-prefix.total(prev,idf,28)/28
            week[ix]=prefix.total(o[ix],idf,7)/7-prefix.total(o[ix],idf,35)/35
        x.extend([annual,week])
        return np.stack(x,axis=-1).astype('float32')

class CalendarResidualNet(nn.Module):
    def __init__(self,nv,nfam,nstore):
        super().__init__()
        self.family=nn.Parameter(torch.randn(1,nfam,10)*.15)
        self.store=nn.Embedding(nstore,8)
        self.series=nn.Embedding(nstore,nfam*5)
        self.weekday=nn.Embedding(7,4)
        self.local=nn.Sequential(nn.Linear(nv+10+5,64),nn.SiLU(),nn.Linear(64,48))
        self.context=nn.Sequential(nn.Linear(8+4+1+nfam*2,48),nn.SiLU(),nn.Linear(48,48))
        self.block=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,64),nn.SiLU(),nn.Linear(64,48))
        self.out=nn.Linear(48,1)
        self.family_head=nn.Parameter(torch.zeros(1,nfam,48))
        self.linear=nn.Linear(nv,1)
        nn.init.zeros_(self.linear.weight)
        # 共享线性层整合日历网络输出与残差水平。
        # 同时学习非线性需求调整。
        with torch.no_grad():
            self.linear.weight[0,:2]=1.
            self.linear.bias.fill_(0.)

    def forward(self,x,store,dow,lead):
        token=self.family.expand(len(x),-1,-1)
        local=self.local(torch.cat([x,token,self.series(store).reshape(len(x),x.shape[1],5)],dim=-1))
        allpromo=x[:,:,-7:-5].flatten(1)
        context=self.context(torch.cat([self.store(store),self.weekday(dow),lead[:,None],allpromo],dim=1))
        h=local+context[:,None]
        h=h+self.block(h)
        return self.linear(x).squeeze(-1)+self.out(h).squeeze(-1)+(h*self.family_head).sum(-1)

def predict_adaptive(panel,data_dir,cutoff,steps=2000,base_steps=2000,seed=919,threads=2):
    e,net=train_calendar(panel,Path(data_dir),cutoff,steps=base_steps,spacing=21,smoothing=.16,seed=313,threads=threads)
    hist=ResidualHistory(net,e)
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    # 训练目标仅来自此前营业日。
    # 日历与促销编码器也只用当前折训练数据。
    day,store=e.day[e.day>=160],e.store[e.day>=160]
    weights=.3+.7*np.exp2((day-e.nt)/220)
    ix=rng.choice(len(day),size=62000,replace=True,p=weights/weights.sum())
    t,s=day[ix],store[ix]
    origin=t-rng.integers(0,e.horizon,len(t))
    chunks=[hist.features(origin[i:i+512],t[i:i+512],s[i:i+512]) for i in range(0,len(s),512)]
    x=torch.from_numpy(np.concatenate(chunks))
    del chunks
    y=e.target[t,s]
    valid=e.valid[t,s]
    st=torch.from_numpy(s)
    dow=e.weekdays[t]
    lead=torch.from_numpy(((t-origin+1)/e.horizon).astype('float32'))
    level=CalendarResidualNet(x.shape[-1],e.nf,e.ns)
    opt=torch.optim.AdamW(level.parameters(),lr=.0015,weight_decay=.006)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00009)
    for _ in range(steps):
        i=torch.randint(len(x),(96,))
        prediction=level(x[i],st[i],dow[i],lead[i])
        loss=((prediction-y[i]).square()*valid[i]).sum()/valid[i].sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(level.parameters(),2.)
        opt.step()
        sch.step()
    test=np.repeat(np.arange(e.nt,e.nt+e.horizon),e.ns)
    s=np.tile(np.arange(e.ns),e.horizon)
    o=np.full_like(test,e.nt)
    z=torch.from_numpy(hist.features(o,test,s))
    level.eval()
    with torch.inference_mode():
        final=level(z,torch.from_numpy(s),e.weekdays[test],torch.from_numpy(((test-o+1)/e.horizon).astype('float32')))
    return np.expm1(final.numpy().clip(min=0)).reshape(e.horizon,-1)