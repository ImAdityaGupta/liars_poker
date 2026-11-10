"""Batched depth-two self-play requests with the same sampled block contract.

No terminal teachers. Exploration chooses actions, but belief updates always
use the selected search iterate, as required by this sampling construction.
"""
import hashlib
import time
import numpy as np
import torch
from scripts.pbs18_core import Tree,normalize
from scripts.pbs18_value_v2 import valid_range


def draw_iterations(n,updates,device):
    return torch.multinomial(torch.arange(1,updates+1,device=device,dtype=torch.float32),n,replacement=True)+1


@torch.no_grad()
def advance_block(tree,policy,x,y,exploration=.25):
    """Return only nonterminal boundary rows, with updated likelihood factors."""
    n=len(x);device=x.device;nodes=torch.zeros(n,device=device,dtype=torch.long)
    x=x.clone();y=y.clone();alive=torch.ones(n,device=device,dtype=torch.bool)
    boundary=torch.zeros(tree.n,device=device,dtype=torch.bool);boundary[tree.boundary]=True
    explorer=torch.randint(2,(n,),device=device)
    cols=torch.arange(tree.k+1,device=device);rows=torch.arange(n,device=device)
    fallbacks=0
    for level in range(tree.depth+1):
        active=alive&~boundary[nodes]
        if not bool(active.any()):break
        actor=(tree.actor+level)%2
        degree=tree.degrees[nodes].long()
        edge=(tree.offsets[nodes,None]+cols[None]).clamp_max(tree.e-1)
        legal=cols[None]<degree[:,None]
        marginal=normalize(x*(y@tree.d.T)) if actor==0 else normalize(y*(x@tree.d))
        probs=(policy[rows[:,None],edge]*marginal[:,None]).sum(2)*legal
        exploratory=(explorer==actor)&(torch.rand(n,device=device)<exploration)
        probs=torch.where(exploratory[:,None],legal.float(),probs)
        probs=torch.where(active[:,None],probs,(cols==0)[None].float())
        action=torch.multinomial(probs,1).flatten();selected=edge[rows,action]
        child=tree.child[selected];raised=active&(child>=0)
        factor=x if actor==0 else y
        updated=factor*policy[rows,selected]
        fallbacks+=int((raised&(updated.sum(1)==0)).sum())
        factor.copy_(torch.where(raised[:,None],valid_range(updated),factor))
        alive&=~(active&(child<0));nodes=torch.where(raised,child,nodes)
    keep=alive&boundary[nodes]
    return dict(indices=rows[keep],nodes=nodes[keep],last=tree.lasts[nodes[keep]],actor=tree.actors[nodes[keep]],
                x=x[keep],y=y[keep],fallbacks=fallbacks)


def row(tree,x,y,values,count=None):
    n=len(x)
    return dict(last=torch.full((n,),tree.last,dtype=torch.long),actor=torch.full((n,),tree.actor,dtype=torch.long),
                x=x.cpu(),y=y.cpu(),v0=values[0].cpu(),v1=values[1].cpu(),
                count=torch.ones(n) if count is None else torch.full((n,),float(count)))


@torch.no_grad()
def collect(net,d,t,episodes=16384,updates=256,batch=2048,node_budget=300000,exploration=.25,log=None):
    """A single frozen network supplies every nonterminal leaf in this round."""
    log=log or (lambda **kw:None);start=time.perf_counter();records=[];trace=[]
    root=d.new_full((1,d.shape[0]),1/d.shape[0]);tree=Tree(d,t,-1,0,depth=2)
    solved=tree.solve(root,root,updates=updates,model=net,graph=d.device.type=='cuda',
                      compute_values=True,evaluate_result=False,return_iterate_values=True,
                      observer=lambda it,p,r:trace.append(p.clone()),observe_every=1)
    records.append(row(tree,root,root,solved['values'],episodes))
    sampled=torch.cat(trace)[draw_iterations(episodes,updates,d.device)-1]
    next_=advance_block(tree,sampled,root.expand(episodes,-1),root.expand(episodes,-1),exploration)
    fallbacks=next_['fallbacks'];states=1;stage=1
    del trace,sampled,solved,tree
    log(kind='collect_stage',stage=0,active=len(next_['last']),target_rows=states,
        weighted_visits=episodes,fallbacks=fallbacks,seconds=time.perf_counter()-start)
    while len(next_['last']):
        groups=sorted(set(zip(next_['last'].tolist(),next_['actor'].tolist())))
        pending=[]
        for last,actor in groups:
            ix=((next_['last']==last)&(next_['actor']==actor)).nonzero().flatten()
            tree=Tree(d,t,last,actor,depth=2)
            chunk=min(batch,max(1,node_budget//tree.n));group_start=time.perf_counter()
            for begin in range(0,len(ix),chunk):
                ids=ix[begin:begin+chunk];x=next_['x'][ids];y=next_['y'][ids]
                solved=tree.solve(x,y,updates=updates,model=net if len(tree.boundary) else None,
                                  sample_iterations=draw_iterations(len(ids),updates,d.device),
                                  graph=d.device.type=='cuda',compute_values=True,evaluate_result=False,
                                  return_iterate_values=True)
                values=solved['values']
                if not all(bool(torch.isfinite(v).all()) for v in values):raise RuntimeError('Nonfinite search target')
                records.append(row(tree,x,y,values));states+=len(x)
                child=advance_block(tree,solved['sampled_policy'],x,y,exploration)
                fallbacks+=child['fallbacks']
                if len(child['last']):pending.append(child)
            log(kind='collect_group',stage=stage,last=last,actor=actor,roots=len(ix),batch=chunk,
                target_rows=states,seconds=time.perf_counter()-group_start)
            del tree,solved
        next_={k:torch.cat([p[k] for p in pending]) for k in ('last','actor','x','y')} if pending else {'last':[]}
        log(kind='collect_stage',stage=stage,active=len(next_['last']),target_rows=states,
            fallbacks=fallbacks,seconds=time.perf_counter()-start)
        stage+=1
        if stage>10:raise AssertionError('Increasing-claim trajectory failed to terminate')
    result={k:torch.cat([r[k] for r in records]) for k in records[0]}
    return result,dict(seconds=time.perf_counter()-start,target_rows=states,
                       weighted_visits=int(result['count'].sum()),fallbacks=fallbacks,stages=stage)


def split_mask(data):
    """Stable PBS-group holdout, including actor-canonical duplicate beliefs."""
    swap=data['actor'][:,None]==1
    xy=torch.cat((torch.where(swap,data['y'],data['x']),torch.where(swap,data['x'],data['y'])),1)
    rounded=np.round(xy.numpy(),6)
    validation=[]
    for last,r in zip(data['last'].tolist(),rounded):
        digest=hashlib.blake2b(str(last).encode()+r.tobytes(),digest_size=8).digest()
        validation.append(last>=0 and int.from_bytes(digest,'little')%8==0)
    return torch.tensor(validation,dtype=torch.bool)
