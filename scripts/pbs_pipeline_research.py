"""Isolated, reproducible frozen-data audits. Never loads the hybrid opponent."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs55_bounded_value import BoundedCompactValue, bounded_heads
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs55_weighted_learning import hand_weights, fit_weighted, normalise
from scripts.pbs55_query_learning import Replay, FIELDS, subset
from scripts.run_pbs30 import atomic_json, save


class ResearchValue(BoundedCompactValue):
    """Keep full factors; add deterministic, inexpensive features, not a lossy PBS."""
    def __init__(self, d, t, c, variant='sqrt', width=512, head='bounded'):
        super().__init__(d, t, c, width=width)
        self.variant, self.head = variant, head
        extra = {'base': 0, 'sqrt': 2*self.h, 'marginal': 2*self.h,
                 'call': 2*self.h, 'all': 6*self.h}[variant]
        self.input_size += extra
        self.trunk[0] = torch.nn.Linear(self.input_size, width, device=d.device, dtype=d.dtype)
        self.register_buffer('call_payoff', ((1-2*t)*d[:, :, None]).permute(2, 0, 1).contiguous())
        if head=='residual':
            assert variant in ('call','all')
            torch.nn.init.zeros_(self.trunk[-1].weight);torch.nn.init.zeros_(self.trunk[-1].bias)

    def canonical_features(self, last, x, y, m0=None, m1=None):
        if m0 is None: m0, m1 = self.marginals(x, y)
        parts = [torch.nn.functional.one_hot(last+1, self.k+1).to(x.dtype),
                 x, y, m0@self.hand_summary, m1@self.hand_summary]
        if self.variant in ('sqrt', 'all'): parts += [x.sqrt(), y.sqrt()]
        if self.variant in ('marginal', 'all'): parts += [m0, m1]
        if self.variant in ('call', 'all'):
            u = self.call_payoff[last.clamp_min(0)]
            c0 = torch.bmm(u, y[:, :, None]).squeeze(-1)/(y@self.deal.T).clamp_min(1e-30)
            c1 = -torch.bmm(x[:, None, :], u).squeeze(1)/(x@self.deal).clamp_min(1e-30)
            parts += [c0*(last>=0)[:, None], c1*(last>=0)[:, None]]
        return torch.cat(parts, 1)

    def features(self, last, x, y, actor):
        x, y = valid_range(x), valid_range(y)
        a = actor.expand(len(x)) if torch.is_tensor(actor) else x.new_full((len(x),), actor)
        swap = (a==1)[:, None]
        x, y = torch.where(swap,y,x), torch.where(swap,x,y)
        return self.canonical_features(last,x,y), x, y, swap

    def project(self, raw, m0, m1):
        if self.head in ('bounded','residual'): return bounded_heads(raw[:, :self.h],raw[:, self.h:],m0,m1)
        # Smooth saturation followed by an exact bounded zero-sum correction.
        a,b = raw[:, :self.h].tanh(),raw[:, self.h:].tanh()
        shift = ((a*m0).sum(1)+(b*m1).sum(1))[:, None]/2
        return (a-shift)/(1+shift.abs()),(b-shift)/(1+shift.abs())

    def from_features(self, f, x, y, swap):
        v0,v1 = self.project(self.raw_from_features(f),*self.marginals(x,y))
        return torch.where(swap,v1,v0), torch.where(swap,v0,v1)

    def raw_from_features(self,f):
        raw=self.trunk(f)
        return raw+f[:,-2*self.h:] if self.head=='residual' else raw

    def counterfactual(self,last,raw_x,raw_y,actor):
        x,y=valid_range(raw_x),valid_range(raw_y)
        sx,sy=raw_x.sum(1,keepdim=True),raw_y.sum(1,keepdim=True)
        if actor==1:x,y,sx,sy=y,x,sy,sx
        masses=y@self.deal.T,x@self.deal
        marginals=normalise(x*masses[0]),normalise(y*masses[1])
        v=self.project(self.raw_from_features(self.canonical_features(last,x,y,*marginals)),*marginals)
        result=v[0]*(masses[0]*sy),v[1]*(masses[1]*sx)
        return result if actor==0 else result[::-1]

    @torch.no_grad()
    def initialize_from_compact(self,state):
        """Exactly preserve old predictions while introducing zero-weight features."""
        if self.head!='bounded':raise ValueError('Exact transfer requires unchanged bounded head')
        current=self.state_dict()
        for key,value in state.items():
            if key=='trunk.0.weight':
                current[key].zero_();current[key][:,:value.shape[1]].copy_(value)
            else:current[key].copy_(value)
        self.load_state_dict(current)


def canonical_keys(data):
    swap=data['actor'][:,None]==1
    xy=torch.cat((torch.where(swap,data['y'],data['x']),torch.where(swap,data['x'],data['y'])),1)
    rounded=np.round(xy.numpy(),6)
    return [hashlib.blake2b(str(last).encode()+r.tobytes(),digest_size=8).digest()
            for last,r in zip(data['last'].tolist(),rounded)]


@torch.no_grad()
def measurements(net, data, weights=None, batch=1024):
    device=net.deal.device; store={k:[] for k in ('error','posterior_error','counterfactual_error','uniform_error',
        'clip','clip_weighted','label_zero_sum','prediction_zero_sum','call_violation','label_call_violation',
        'support','effective_support')}
    for start in range(0,len(data['last']),batch):
        z={k:data[k][start:start+batch].to(device) for k in FIELDS}
        x,y=z['x'],z['y'];f,xx,yy,swap=net.features(z['last'],x,y,z['actor'])
        raw=net.raw_from_features(f) if isinstance(net,ResearchValue) else net.trunk(f)
        m0,m1=net.marginals(xx,yy)
        shift=((raw[:,:net.h]*m0).sum(1)+(raw[:,net.h:]*m1).sum(1))[:,None]/2
        clipped=((raw-shift).abs()>1).float()
        pred=net.from_features(f,xx,yy,swap)
        wt=hand_weights(net.deal,x,y,.1);post=hand_weights(net.deal,x,y,0);cf=hand_weights(net.deal,x,y,1)
        errors=[(pred[s]-z[f'v{s}']).square() for s in (0,1)]
        for name,w in (('error',wt),('posterior_error',post),('counterfactual_error',cf)):
            store[name].append(torch.stack([(errors[s]*w[s]).sum(1) for s in (0,1)],1).cpu())
        store['uniform_error'].append(torch.stack([e.mean(1) for e in errors],1).cpu())
        cw=torch.cat((torch.where(swap,wt[1],wt[0]),torch.where(swap,wt[0],wt[1])),1)/2
        store['clip'].append(clipped.mean(1).cpu());store['clip_weighted'].append((clipped*cw).sum(1).cpu())
        store['label_zero_sum'].append(sum((z[f'v{s}']*post[s]).sum(1) for s in (0,1)).cpu())
        store['prediction_zero_sum'].append(sum((pred[s]*post[s]).sum(1) for s in (0,1)).cpu())
        u=((1-2*net.truth[:,:,z['last'].clamp_min(0)])*net.deal[:,:,None]).permute(2,0,1)
        call0=torch.bmm(u,y[:,:,None]).squeeze(-1)/(y@net.deal.T).clamp_min(1e-30)
        call1=-torch.bmm(x[:,None,:],u).squeeze(1)/(x@net.deal).clamp_min(1e-30)
        # Sign for the actual caller: seat zero calls against positive claimant value;
        # swap game-role signs when seat one acts.
        sign=torch.where(z['actor']==0,1.,-1.)[:,None]
        calls=(call0*sign,call1*sign)
        for name,values in (('call_violation',pred),('label_call_violation',(z['v0'],z['v1']))):
            violation=sum(((calls[s]-values[s]).clamp_min(0)*post[s]).sum(1)*(z['actor']==s)
                          for s in (0,1))*(z['last']>=0)
            store[name].append(violation.cpu())
        store['support'].append(torch.stack([(p>1e-7).sum(1) for p in post],1).cpu())
        store['effective_support'].append(torch.stack([1/p.square().sum(1).clamp_min(1e-30) for p in post],1).cpu())
    return {k:torch.cat(v) for k,v in store.items()}


def summarize_measurements(metrics, data, weights):
    groups={'all':torch.ones(len(weights),dtype=torch.bool),'training':~data['validation'],
        'validation':data['validation'],'early':data['last']<23,
        'middle':(data['last']>=23)&(data['last']<46),'late':data['last']>=46,
        'selfplay':data['source']==0,'queries':data['source']==1,'opening':data['last']<0,
        'latest':data['birth']==data['birth'].max(),'old_10plus':data['birth']<data['birth'].max()-9}
    result={}
    for name,mask in groups.items():
        if not bool(mask.any()):continue
        w=weights[mask];mass=float(w.sum());w=w/w.sum()
        entry=dict(rows=int(mask.sum()),sampling_mass=mass)
        for k,e in metrics.items():
            a=e[mask];ww=w[:,None] if a.ndim>1 else w
            v=(a*ww).sum(0)
            if 'error' in k:entry[k.replace('error','rmse')]=v.sqrt().tolist()
            elif 'zero_sum' in k:entry[k+'_abs_mean']=float((a.abs()*w).sum());entry[k+'_max_abs']=float(a.abs().max())
            else:entry[k]=v.tolist()
        result[name]=entry
    return result


def audit(a, checkpoint, replay, d,t,c,log):
    start=time.perf_counter();data=replay.data;weights=replay.weights(checkpoint['active']['round'])
    net=BoundedCompactValue(d,t,c).to(d.device).eval();net.load_state_dict(checkpoint['model'])
    log(kind='audit_predictions',rows=len(weights))
    metrics=measurements(net,data);groups=summarize_measurements(metrics,data,weights)
    keys=canonical_keys(data);unique,inv=np.unique(np.asarray(keys,dtype='S8'),return_inverse=True)
    inverse=torch.from_numpy(inv);n=len(unique);counts=torch.bincount(inverse,minlength=n)
    repeated=counts[inverse]>1
    # Best possible prediction for identical inputs under the actual row weights.
    sums=torch.zeros(n);sums.scatter_add_(0,inverse,weights)
    irreducible=[];within=[]
    for s in (0,1):
        target=data[f'v{s}'];swap=data['actor']==1
        target=torch.where(swap[:,None],data[f'v{1-s}'],target)
        mean=torch.zeros(n,target.shape[1]);mean.index_add_(0,inverse,target*weights[:,None]);mean/=sums[:,None].clamp_min(1e-30)
        # Weighted-hand version computed below using per-PBS same weights.
        err=(target-mean[inverse]).square()
        ww=[]
        for begin in range(0,len(weights),2048):
            sl=slice(begin,begin+2048);x,y=data['x'][sl].to(d.device),data['y'][sl].to(d.device)
            sw=data['actor'][sl].to(d.device)[:,None]==1
            w=hand_weights(d,x,y)
            ww.append(torch.where(sw,w[1-s],w[s]).cpu())
        errors=(err*torch.cat(ww)).sum(1)
        irreducible.append(float((errors*weights).sum().sqrt()))
        within.append(float((errors[repeated]*weights[repeated]).sum().div(weights[repeated].sum()).sqrt()))
    leakage=0
    for val in (True,False):
        ids=set(inv[data['validation'].numpy()==val].tolist())
        if val:val_ids=ids
        else:leakage=len(val_ids&ids)
    result=dict(groups=groups,duplicate=dict(unique=n,total=len(weights),repeated_rows=int(repeated.sum()),
        repeated_mass=float(weights[repeated].sum()),max_multiplicity=int(counts.max()),
        irreducible_rmse=irreducible,within_duplicates_rmse=within,holdout_overlap_groups=leakage),
        finite=all(bool(torch.isfinite(data[k]).all()) for k in ('x','y','v0','v1','count')),
        target_max_abs=max(float(data[k].abs().max()) for k in ('v0','v1')),
        ages={str(int(i)):dict(rows=int((data['birth']==i).sum()),mass=float(weights[data['birth']==i].sum())) for i in data['birth'].unique()},
        seconds=time.perf_counter()-start)
    atomic_json(Path(a.out)/'audit.json',result);save(Path(a.out)/'audit_rows.pt',metrics)
    log(kind='audit_complete',result=result)


def fit_screen(a,checkpoint,replay,d,t,c,log):
    data=replay.data;weights=replay.weights(checkpoint['active']['round']);out=Path(a.out)
    arms=[('warm_3e5','base','bounded',3e-5,True,'huber'),
          ('warm_3e4','base','bounded',3e-4,True,'huber'),
          ('warm_mse','base','bounded',1e-4,True,'mse'),
          ('cold_base','base','bounded',3e-4,False,'huber'),
          ('cold_sqrt','sqrt','bounded',3e-4,False,'huber'),
          ('cold_call','call','bounded',3e-4,False,'huber'),
          ('cold_all','all','bounded',3e-4,False,'huber'),
          ('cold_all_smooth','all','smooth',3e-4,False,'huber'),
          ('cold_call_residual','call','residual',3e-4,False,'huber'),
          ('cold_all_residual','all','residual',3e-4,False,'huber'),
          ('warm_call','call','bounded',1e-4,True,'huber'),
          ('warm_all','all','bounded',1e-4,True,'huber')]
    if a.arms:arms=[r for r in arms if r[0] in a.arms.split(',')]
    results=[json.loads(p.read_text()) for p in sorted(out.glob('fit_*.json')) if p.name!='fit_screen.json']
    for name,variant,head,lr,warm,loss in arms:
        path=out/f'fit_{name}.json'
        if path.exists():continue
        torch.manual_seed(91109)
        simple=warm and variant=='base'
        net=BoundedCompactValue(d,t,c).to(d.device) if simple else ResearchValue(d,t,c,variant,head=head).to(d.device)
        if warm:
            if simple:net.load_state_dict(checkpoint['model'])
            else:net.initialize_from_compact(checkpoint['model'])
        opt=torch.optim.Adam(net.parameters(),lr=lr)
        if simple:opt.load_state_dict(copy.deepcopy(checkpoint['optimizer']))
        log(kind='screen_start',arm=name,steps=a.steps,lr=lr)
        fitted=fit_weighted(net,opt,[{k:data[k] for k in FIELDS}],steps=a.steps,batch=1024,lr=lr,
            sampling_weights=weights,validation_mask=data['validation'],diagnostics=True,loss_kind=loss,
            fresh_mask=data['birth']==checkpoint['active']['round'],
            check_every=500,log=lambda **kw:log(arm=name,**kw))
        result=dict(arm=name,variant=variant,head=head,lr=lr,warm=warm,fit=fitted)
        # Fresh means birth round43, not every row in the single concatenated dict.
        metrics=measurements(net,data);result['groups']=summarize_measurements(metrics,data,weights)
        save(out/f'model_{name}.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),variant=variant,
            head=head,architecture='bounded_compact' if simple else 'pipeline_research',width=512))
        atomic_json(path,result);results.append(result);atomic_json(out/'fit_screen.json',results)
        log(kind='screen_complete',arm=name,result=result)
        del net,opt;torch.cuda.empty_cache()


def main(a):
    import fcntl
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    def log(**kw):
        event=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.manual_seed(91109)
        d,t,c=game55('cuda');z=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        replay=Replay();replay.load_state_dict(z['replay'])
        if a.mode in ('audit','all') and not (out/'audit.json').exists():audit(a,z,replay,d,t,c,log)
        if a.mode in ('fit','all'):fit_screen(a,z,replay,d,t,c,log)
        log(kind='complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('audit','fit','all'),default='all')
    p.add_argument('--checkpoint',default='artifacts/pbs55_fresh_data_20261108/checkpoint.pt')
    p.add_argument('--out',default='artifacts/pbs55_pipeline_20261109');p.add_argument('--steps',type=int,default=16000)
    p.add_argument('--arms',default='');main(p.parse_args())
