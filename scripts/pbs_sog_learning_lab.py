"""Isolated components for bounded cold-learning studies; old runs untouched."""
import gc,hashlib,time
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from scripts.pbs_representation import make_model,compact_state,SharedHandDecoder,descriptors
from scripts.pbs_sog import SOGSearch
from scripts.run_pbs_sog import history_for

def model(d,t,c,arch='small',seed=211101,state=None):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    if arch=='bayesian_matrix':
        from scripts.pbs_sog_bayesian_choice import BayesianMatrixValue
        net=BayesianMatrixValue(d,t)
        if state is not None:
            got=net.load_state_dict(state,strict=False)
            assert not got.unexpected_keys and 'correction' not in got.missing_keys
        net.prepare();return net.eval()
    if arch in ('matrix','matrix_choice'):
        from scripts.pbs_sog_matrix_value import MatrixValue,ChoiceMatrixValue
        net=(MatrixValue if arch=='matrix' else ChoiceMatrixValue)(d,t)
        if state is not None:
            got=net.load_state_dict(state,strict=False)
            assert not got.unexpected_keys and 'correction' not in got.missing_keys
        net.prepare();return net.eval()
    rational=arch.endswith('_rational');arch=arch.removesuffix('_rational')
    width=512 if arch=='large' else 128
    net=make_model(d,t,c,dict(kind='augmented_density',baseline='call',width=width))
    if arch=='linear':net.trunk=nn.Sequential(nn.Linear(net.input_size,2*len(d)))
    elif arch=='small':net.trunk=nn.Sequential(nn.Linear(net.input_size,128),nn.SiLU(),nn.Linear(128,2*len(d)))
    elif arch=='shared':net.trunk=SharedHandDecoder(net.input_size,len(d),t.shape[-1],descriptors(c)[-1],width=128,hidden=32)
    elif arch=='messages':
        from scripts.pbs_sog_hand_messages import HandMessages
        net.trunk=HandMessages(net.input_size,d,t.shape[-1],descriptors(c)[-1])
    elif arch!='large':raise ValueError(arch)
    if arch in ('linear','small'):
        nn.init.zeros_(net.trunk[-1].weight);nn.init.zeros_(net.trunk[-1].bias)
    if arch!='large':net.trunk.to(d)
    # Retain exactly the augmented-density input layout; change compose only.
    if rational:net.kind='rational'
    if state is not None:
        got=net.load_state_dict(state,strict=False)
        assert not got.unexpected_keys and not(set(dict(net.named_parameters()))&set(got.missing_keys))
    return net.eval()

class CallLeaf:
    """Exactly the zero-residual CALL model, without feature construction/MLP.

    Retains the exact same compose/projection arithmetic as the original model.
    Do not use this adapter after a learned correction becomes nonzero.
    """
    baseline_kind='call'
    def __init__(self,net):
        self.deal,self.call_payoff,self.compose=net.deal,net.call_payoff,net.compose
        self.h=len(net.deal)
    def feature_parts(self,last,x,y,actor,*args,**kwargs):return x
    def trunk(self,features):return features.new_zeros(len(features),2*self.h)

def enforce_actor_call_floor(values,baseline,marginals,actor):
    """Respect a legal CALL option, keeping bounds and posterior zero sum.

    The acting head is raised to its exact CALL value. The other head spends
    the resulting mean increase proportionally to its available room above -1.
    This is a necessary value constraint, not a full feasibility certificate.
    """
    actor=int(actor);other=1-actor;out=list(values)
    # Exact CALL is bounded, but independent float32 contractions can differ
    # by a few ulps at +/-1. Do not convert an ulp-sized mean correction into
    # an O(1) change of counterfactual hands when the other posterior has no
    # remaining room. This preserves zero sum to the arithmetic tolerance.
    raised=torch.maximum(values[actor],baseline[actor].clamp(-1,1))
    delta=((raised-values[actor])*marginals[actor]).sum(1,keepdim=True)
    room=((values[other]+1)*marginals[other]).sum(1,keepdim=True)
    tolerance=16*torch.finfo(values[actor].dtype).eps
    fraction=torch.where(delta>tolerance,(delta/room.clamp_min(tolerance)).clamp(0,1),0.)
    out[actor]=raised;out[other]=values[other]-fraction*(values[other]+1)
    return tuple(out)

class ActorFloorLeaf:
    """Inference-only structural constraint; each local tree has one leaf actor."""
    def __init__(self,net):self.net=net;self.actor=None
    def __getattr__(self,name):return getattr(self.net,name)
    def feature_parts(self,last,x,y,actor,*args,**kwargs):
        self.actor=int(actor)
        return self.net.feature_parts(last,x,y,actor,*args,**kwargs)
    def compose(self,raw,c0,c1,m0,m1):
        assert self.actor is not None
        return enforce_actor_call_floor(self.net.compose(raw,c0,c1,m0,m1),(c0,c1),(m0,m1),self.actor)

def split(row):return int(hashlib.sha256(str(row['history']).encode()).hexdigest()[:8],16)%5

def diverse_rows(rows,n,seed=17):
    """Prefer distinct public histories, stratified by public ply then claim band."""
    rng=np.random.default_rng(seed);groups=defaultdict(list)
    for r in rows:groups[(min(3,(r['ply']-1)//4),min(5,r['last']//12))].append(r)
    for v in groups.values():rng.shuffle(v)
    ordered=[];seen=set()
    while groups and len(ordered)<n:
        for key in list(groups):
            vv=groups[key]
            j=next((j for j,r in enumerate(vv) if r['history'] not in seen),len(vv)-1)
            r=vv.pop(j);ordered.append(r);seen.add(r['history'])
            if not vv:del groups[key]
            if len(ordered)>=n:break
    return ordered

@torch.no_grad()
def label_rows(d,t,net,rows,updates=512,log=lambda **v:None,extra_edges=4096,batch=32):
    groups=defaultdict(list);out=[]
    for r in rows:groups[r['last'],r['actor']].append(r)
    start=time.perf_counter()
    for (last,actor),rr in sorted(groups.items()):
        for begin in range(0,len(rr),batch):
            bb=rr[begin:begin+batch];x=torch.stack([r['x'] for r in bb]).to(d);y=torch.stack([r['y'] for r in bb]).to(d)
            tic=time.perf_counter();q=SOGSearch(d,t,net,updates=updates,extra_edges=extra_edges).solve(history_for(last,actor),x,y)
            v=q.labels();assert all(torch.isfinite(z).all() and z.abs().max()<=1.001 for z in v)
            for i,r in enumerate(bb):out.append(dict(r,v0=v[0][i].cpu(),v1=v[1][i].cpu(),teacher_updates=updates))
            log(stage='labels',completed=len(out),requested=len(rows),last=last,batch=len(bb),updates=updates,
                seconds=time.perf_counter()-tic,gap=q.metrics['entered_leaf_game_gap_mean'])
            del q,v,x,y;gc.collect();torch.cuda.empty_cache()
    return out,time.perf_counter()-start

class FitData:
    def __init__(self,net,rows,*,build_features=True):
        self.rows=rows;dev=net.deal.device
        self.x=torch.stack([r['x'] for r in rows]).to(dev);self.y=torch.stack([r['y'] for r in rows]).to(dev)
        self.last=torch.tensor([r['last'] for r in rows],device=dev);self.actor=torch.tensor([r['actor'] for r in rows],device=dev)
        self.target=torch.stack([torch.cat((r['v0'],r['v1'])) for r in rows]).to(dev)
        self.train=torch.tensor([i for i,r in enumerate(rows) if split(r)!=0],device=dev)
        self.valid=torch.tensor([i for i,r in enumerate(rows) if split(r)==0],device=dev)
        assert len(self.train)>0 and len(self.valid)>0
        with torch.no_grad():
            if build_features:
                fs=[]
                for i in range(0,len(rows),128):
                    sl=slice(i,i+128);fs.append(net.features(self.last[sl],self.x[sl],self.y[sl],self.actor[sl])[0])
                self.f=torch.cat(fs)
            self.posterior=torch.cat(net.marginals(self.x,self.y),1)/2
            self.weights=.5/self.target.shape[1]+.5*self.posterior
            if build_features:self.baseline=self.f[:,-self.target.shape[1]:]
    def predict(self,net,ix):
        return torch.cat(net.from_features(self.f[ix],self.x[ix],self.y[ix],torch.zeros(len(ix),1,dtype=torch.bool,device=self.x.device)),1)
    @torch.no_grad()
    def metrics(self,net,ix=None):
        ix=self.valid if ix is None else ix;errors=[];base=[];raw=[];zero=[]
        for ids in ix.split(256):
            pred=self.predict(net,ids);e=(pred-self.target[ids]).square()
            errors.extend((e*self.posterior[ids]).sum(1).cpu().tolist());raw.extend(e.mean(1).cpu().tolist())
            base.extend(((self.baseline[ids]-self.target[ids]).square()*self.posterior[ids]).sum(1).cpu().tolist())
            zero.extend((self.target[ids]*self.posterior[ids]).sum(1).abs().cpu().tolist())
        return dict(n=len(ix),rmse=float(np.mean(raw)**.5),weighted_rmse=float(np.mean(errors)**.5),
                    baseline_weighted_rmse=float(np.mean(base)**.5),target_zero_sum_error=float(np.mean(zero)))

class FloorFitData(FitData):
    """Fit the same constrained values that the CALL-floor agent will query."""
    def predict(self,net,ix):
        pred=super().predict(net,ix).chunk(2,1)
        base=self.baseline[ix].chunk(2,1)
        marginal=(2*self.posterior[ix]).chunk(2,1)
        a=torch.cat(enforce_actor_call_floor(pred,base,marginal,0),1)
        b=torch.cat(enforce_actor_call_floor(pred,base,marginal,1),1)
        return torch.where(self.actor[ix,None]==0,a,b)

def fit(net,data,steps,optimizer=None,lr=1e-4,batch=512,log=lambda **v:None,checkpoints=(0,250,1000,2000,8000)):
    optimizer=optimizer or torch.optim.Adam(net.parameters(),lr=lr);tic=time.perf_counter();net.train()
    for step in range(steps+1):
        if step in checkpoints or step==steps:
            log(stage='fit',step=step,seconds=time.perf_counter()-tic,train=data.metrics(net,data.train),valid=data.metrics(net))
        if step==steps:break
        ids=data.train[torch.randint(len(data.train),(min(batch,len(data.train)),),device=data.x.device)]
        pred=data.predict(net,ids)
        loss=(torch.nn.functional.smooth_l1_loss(pred,data.target[ids],reduction='none')*data.weights[ids]).sum(1).mean()
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step()
    net.eval();return optimizer,time.perf_counter()-tic

def save_model(path,net,arch,**metadata):
    torch.save(dict(model={k:v.cpu() for k,v in compact_state(net).items()},arch=arch,**metadata),path)
