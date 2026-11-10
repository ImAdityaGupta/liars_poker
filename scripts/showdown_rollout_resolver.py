"""One own-decision rollout resolver after the frozen early policy.

All actions/all hands; opponent privately chooses a continuation AFTER seeing
the action. Exact CALL, fixed-policy sampled suffixes, no learned value model.
This is an unsafe posterior-range restricted game, not a safety guarantee.
"""
import hashlib
from pathlib import Path
import time
import numpy as np
import torch
from scripts.showdown_four_meta_core import D1Oracle


def root_seed(key,seed,stream):
    raw=','.join(map(str,(*key,seed,stream))).encode()
    return int.from_bytes(hashlib.blake2b(raw,digest_size=4).digest(),'little')


def uniforms(pair,replica,depth,seed):
    """Stateless GPU draws: same deal/replica/turn across sibling actions/menu.

    All arithmetic is bounded below 2**63; batch/order invariant. This couples
    samples for variance reduction, not policy decisions across hidden hands.
    """
    x=(pair.long()*1000003+replica.long()*9176+depth*611953+seed)&0xffffffff
    x=(((x>>16)^x)*0x45d9f3b)&0xffffffff
    x=(((x>>16)^x)*0x45d9f3b)&0xffffffff
    x=(x>>16)^x
    return ((x>>8).float()+.5)/16777216.


@torch.no_grad()
def root_ranges(g,history):
    """Exact baseline reach factors; one intervention means prefix is frozen."""
    claims=history.nonzero().flatten()
    r=[torch.ones(len(z),device=g.device) for z in g.hands]
    h=torch.zeros((1,g.k),device=g.device)
    for depth,claim in enumerate(claims):
        actor=depth%2;r[actor]*=g.probabilities(h,actor)[0,:,claim+1].float()
        h[0,claim]=1
    deal=torch.zeros(len(g.hands[0]),len(g.hands[1]),device=g.device)
    deal[g.pairs[:,0],g.pairs[:,1]]=g.weights.float()
    joint=deal*r[0][:,None]*r[1][None]
    return joint/joint.sum().clamp_min(1e-30),r


@torch.no_grad()
def menu_values(g,oracle,key,reps,seed,stream=0,trajectory_batch=131072,first_only=False):
    """V[own hand,other hand,action,menu], signed own utility.

    Menu: frozen hybrid, frozen full D1(reference), always call. Conditional
    raise sampling splits off exact call expectation at every neural step.
    Random stream is keyed by public root, deal, replicate and absolute depth.
    """
    seat=len(key)%2;other=1-seat;k=g.k;device=g.device
    claims=torch.arange(key[-1]+1,k,device=device);cols=torch.cat((claims.new_zeros(1),claims+1))
    n=len(g.pairs);width=len(claims)
    values=torch.zeros(len(g.hands[0]),len(g.hands[1]),len(cols),3,device=device)
    sign=1 if seat==0 else -1
    call=g.terminal(torch.full((n,),key[-1],device=device),g.pairs,seat).float()*sign
    values[g.pairs[:,0],g.pairs[:,1],0]=call[:,None]
    if not width:return (values if seat==0 else values.transpose(0,1)),cols
    # Immediate opponent CALL after our raise: exact, separately for every deal.
    exact=(2*g.truth[0][g.pairs[:,0],g.pairs[:,1]][:,claims]-1).float()
    values[g.pairs[:,0],g.pairs[:,1],1:,2]=exact
    total=width*n*reps;counterseed=root_seed(key,seed,stream)
    for menu in (0,1):
        result=torch.empty(total,device=device)
        for begin in range(0,total,trajectory_batch):
            ids=torch.arange(begin,min(total,begin+trajectory_batch),device=device)
            pairids=(ids//reps)%n;replicas=ids%reps;pairs=g.pairs[pairids]
            h=torch.zeros(len(ids),k,device=device);h[:,list(key)]=1
            h[torch.arange(len(ids),device=device),claims[ids//(n*reps)]]=1
            mass=torch.ones(len(ids),device=device);result[ids]=0
            for depth in range(len(key)+1,k+1):
                if not len(ids):break
                actor=depth%2;last=g.last(h)
                forced=last==k-1
                if bool(forced.any()):result[ids[forced]]+=mass[forced]*g.terminal(last[forced],pairs[forced],actor).float()*sign
                keep=~forced;ids,pairids,replicas,pairs,h,mass=(z[keep] for z in (ids,pairids,replicas,pairs,h,mass))
                if not len(ids):break
                if menu==1 and actor==other and (not first_only or depth==len(key)+1):
                    action=oracle.actions(h,pairs[:,actor]);call=(action==0).float()
                else:
                    p=g.actual_probs(h,pairs[:,actor],actor).float()
                    call=p[:,0];cdf=p[:,1:].cumsum(1)
                    u=uniforms(pairids,replicas,depth,counterseed)
                    action=torch.searchsorted(cdf.contiguous(),(u*cdf[:,-1])[:,None].contiguous(),right=True).squeeze(1).clamp_max(k-1)+1
                result[ids]+=mass*call*g.terminal(g.last(h),pairs,actor).float()*sign
                mass*=1-call;keep=(mass>0)&(action>0)
                ids,pairids,replicas,pairs,h,mass,action=(z[keep] for z in (ids,pairids,replicas,pairs,h,mass,action))
                if len(ids):h[torch.arange(len(ids),device=device),action-1]=1
            if len(ids):raise RuntimeError('Rollout did not terminate')
        means=result.reshape(width,n,reps).mean(2).T
        values[g.pairs[:,0],g.pairs[:,1],1:,menu]=means
    return (values if seat==0 else values.transpose(0,1)),cols


def worst_value(values,joint,policy):
    """Opponent sees the action, then chooses menu privately for its own hand."""
    by_action_hand_menu=torch.einsum('xy,xa,xyak->ayk',joint,policy,values)
    return by_action_hand_menu.min(2).values.sum()


@torch.no_grad()
def solve_menu(values,joint,reference,updates=100,checkpoints=(),return_audits=False):
    n0,n1,actions,menus=values.shape
    mass=joint.sum(1)
    p=reference.clone();q=torch.full((actions,n1,menus),1/menus,device=values.device)
    rp=.01*p*mass[:,None];rq=torch.zeros_like(q)
    average=torch.zeros_like(p);q_average=torch.zeros_like(q);snapshots={};audits={}
    weighted=values*joint[:,:,None,None]
    for iteration in range(1,updates+1):
        v=torch.einsum('xyak,ayk->xa',weighted,q)
        w=-torch.einsum('xyak,xa->ayk',weighted,p)
        rp=(rp+v-(v*p).sum(1,keepdim=True)).clamp_min(0)
        rq=(rq+w-(w*q).sum(2,keepdim=True)).clamp_min(0)
        average+=iteration*p
        q_average+=iteration*q
        p=torch.where(rp.sum(1,keepdim=True)>0,rp/rp.sum(1,keepdim=True).clamp_min(1e-30),reference)
        q=torch.where(rq.sum(2,keepdim=True)>0,rq/rq.sum(2,keepdim=True).clamp_min(1e-30),torch.full_like(q,1/menus))
        if iteration in checkpoints:
            snapshots[iteration]=average/average.sum(1,keepdim=True)
            if return_audits:
                qq=q_average/q_average.sum(2,keepdim=True)
                upper=torch.einsum('xyak,ayk->xa',weighted,qq).max(1).values.sum()
                lower=worst_value(values,joint,snapshots[iteration])
                audits[iteration]=dict(lower=float(lower),upper=float(upper),gap_win_rate=float((upper-lower)/2))
    final=average/average.sum(1,keepdim=True)
    # Preserve reference on genuinely zero-own-support hand rows.
    final=torch.where(mass[:,None]>0,final,reference)
    return (final,snapshots,audits) if return_audits else (final,snapshots)


class RolloutResolver:
    """Frozen source everywhere except one specified own-decision depth.

    Resolves ALL requested roots; caching never limits coverage. Stable keyed
    rollout streams make policy independent of evaluator query order/batching.
    """
    def __init__(self,g,*,seat=0,reps=2,updates=100,mix=.25,seed=20261102,
                 trajectory_batch=131072,directory=None,first_only=False,log=None):
        self.g,self.seat=g,seat;self.depth=4+seat
        self.reps,self.updates,self.mix,self.seed=reps,updates,mix,seed
        self.trajectory_batch=trajectory_batch;self.first_only=first_only
        self.oracle=D1Oracle(g.policy,1-seat,public_batch=1024,child_batch=4096)
        self.directory=Path(directory) if directory else None
        if self.directory:self.directory.mkdir(parents=True,exist_ok=True)
        self.cache={};self.log=log;self.stats=dict(roots=0,value_seconds=0.,solve_seconds=0.)
        self.deadline=float('inf')

    @torch.no_grad()
    def resolve(self,key):
        if key in self.cache:return self.cache[key]
        if time.monotonic()>self.deadline:raise TimeoutError('Resolver evaluation budget exhausted')
        g=self.g;h=torch.zeros((1,g.k),device=g.device);h[:,list(key)]=1
        reference=g.probabilities(h,self.seat)[0].float()
        path=self.directory/('_'.join(map(str,key))+'.pt') if self.directory else None
        if path is not None and path.exists():
            saved=torch.load(path,map_location=g.device,weights_only=True)
            assert saved['config']==self.config()
            solved=saved['solved']
        else:
            joint,_=root_ranges(g,h[0]);joint=joint if self.seat==0 else joint.T
            if joint.sum()==0 or key[-1]==g.k-1:solved=reference.clone()
            else:
                begin=time.perf_counter()
                values,cols=menu_values(g,self.oracle,key,self.reps,self.seed,trajectory_batch=self.trajectory_batch,first_only=self.first_only)
                self.stats['value_seconds']+=time.perf_counter()-begin
                begin=time.perf_counter();p,_=solve_menu(values,joint,reference[:,cols],self.updates)
                self.stats['solve_seconds']+=time.perf_counter()-begin
                solved=torch.zeros_like(reference);solved[:,cols]=p
            if path is not None:torch.save(dict(config=self.config(),solved=solved.cpu()),path)
            self.stats['roots']+=1
            if self.log:self.log(stage='resolved_root',history=list(key),**self.stats)
        # Reference and solved both contain every legal action, no support loss.
        result=(1-self.mix)*reference+self.mix*solved
        self.cache[key]=result
        return result

    def config(self):
        return dict(seat=self.seat,reps=self.reps,updates=self.updates,seed=self.seed,first_only=self.first_only)

    @torch.no_grad()
    def probabilities(self,histories,actor):
        result=self.g.probabilities(histories,actor).float()
        if actor!=self.seat or self.mix==0:return result
        eligible=(histories.sum(1)==self.depth).nonzero().flatten()
        for row in eligible.tolist():
            key=tuple(histories[row].nonzero().flatten().tolist())
            result[row]=self.resolve(key)
        return result
