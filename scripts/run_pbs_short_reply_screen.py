"""Test cheap local reply models against saved expensive D1 action values.

All inputs belong to attacker construction, not scoring hands/private draws.
This does not change the independently played defender.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_current_half_learning import CurrentHalfEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs_surrogate_attacker import load_opening_mean
from scripts.run_pbs_surrogate_audit import SOURCE,OUT,open_db,read,event
from scripts.run_pbs30 import atomic_json


def root_ranges(topology,mean,h):
    _,path,boundary=topology.route(0,h)
    assert boundary==h,'This approximation only applies at an actual opening boundary'
    result=[]
    for seat in (0,1):
        own=[e for s,e in path if s==seat]
        raw=mean[own[-1]][None].clone() if own else mean.new_ones(1,mean.shape[-1])
        result.append(valid_range(raw))
    return result


@torch.no_grad()
def solve_replies(d,t,net,last,x,y,updates):
    tree=SharedMassTree(d,t,last,0,depth=2,shared_calls=True)
    engine=CurrentHalfEngine(tree,net,len(x),False,graph=True,refresh=4,share_graph_pool=True)
    engine.x.copy_(x);engine.y.copy_(y);engine.draws.fill_(max(updates));engine.reset();engine.real_rows=len(x)
    result={};torch.cuda.synchronize();start=time.perf_counter()
    for it in range(1,max(updates)+1):
        engine.advance(it)
        if it in updates:
            # At the root own reach is one. Linear average of p0 is exact.
            p=engine.averages[0][0].clone()
            full=p.new_zeros(len(x),70,len(d));full[:,0]=p[:,0];full[:,last+2:]=p[:,1:]
            result[it]=full.permute(0,2,1).cpu()
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    del engine,tree;gc.collect();torch.cuda.empty_cache()
    return result,seconds


def candidate_histories(tag,lookup,topo,limit):
    db=open_db(tag,0);candidates=[]
    for (raw,) in db.execute("SELECT hid FROM block_arrays WHERE kind='decision'"):
        h=int(raw,16)
        if h.bit_count()!=3 or h.bit_length()>40:continue
        possible=True
        for a in range(h.bit_length(),68):
            root=h|(1<<a);boundary=topo.route(0,root)[2]
            if boundary is None:continue
            if boundary!=root or any((root,p) not in lookup for p in range(8)):possible=False;break
        if possible:candidates.append(h)
    db.close();return sorted(candidates,key=lambda h:(h.bit_length(),h))[:limit]


def audit_q(d,t,db,h,replies):
    r=read(db,'behavior',h)[0];mass=d.double().cpu()*torch.tensor(r)[None];weights=mass.sum(1).numpy();weights/=weights.sum();mass/=mass.sum(1,keepdim=True)
    trueq=read(db,'decision',h)[1];truth=t.double().cpu();result={}
    for name,ps in replies.items():
        q=np.full_like(trueq,-np.inf);q[:,0]=(mass*(1-truth[:,:,h.bit_length()-1])).sum(1).numpy()
        for a,p in ps.items():
            p=p.double();p/=p.sum(1,keepdim=True).clamp_min(1e-300)
            payoff=p[None,:,0]*truth[:,:,a]+torch.einsum('yb,xyb->xy',p[:,1:],1-truth)
            q[:,a+1]=(mass*payoff).sum(1).numpy()
        choice=q.argmax(1);loss=trueq.max(1)-trueq[np.arange(len(d)),choice]
        result[name]=dict(q_loss=float(weights@loss),agreement=float(weights@(loss<1e-6)),
            q_rmse=float(np.sqrt(np.mean((q[np.isfinite(q)]-trueq[np.isfinite(q)])**2))))
    return result


def main(a):
    if a.wait_pid:
        while Path(f'/proc/{a.wait_pid}').exists():time.sleep(5)
    d,t,c=setup();net=HalfCallValue(d,t,c).eval();net.zero_residual=True;updates=list(map(int,a.updates.split(',')))
    result=[]
    for tag in a.tags.split(','):
        event(kind='short_reply_load',target=tag)
        topo,mean,meta=load_opening_mean(SOURCE/'preserved_openings'/tag)
        inputs=torch.load(SOURCE/'preserved_openings'/tag/'query_inputs.pt',map_location='cpu',weights_only=False)
        lookup={(int(r['root']),r['particle']):r for r in inputs if r['seat']==0}
        histories=candidate_histories(tag,lookup,topo,a.histories)
        db=open_db(tag,0);event(kind='short_reply_histories_selected',target=tag,histories=[str(h) for h in histories])
        for h in histories:
            replies={f'{mode}_T{T}':{} for mode in ('eight','mean_belief','final_opening') for T in updates}
            timings=[];start=time.perf_counter()
            for claim in range(h.bit_length(),69):
                root=h|(1<<claim);node,path,boundary=topo.route(0,root)
                if claim==68:
                    p=torch.zeros(246,70);p[:,0]=1
                    for row in replies.values():row[claim]=p
                    continue
                if boundary is None:
                    ee=topo.outgoing(node);m=mean[ee].T.double();p=m.new_zeros(246,70);p[:,topo.column[ee]]=m/m.sum(1,keepdim=True).clamp_min(1e-300)
                    p[m.sum(1)==0,0]=1
                    for row in replies.values():row[claim]=p
                    continue
                parts=[lookup[root,i] for i in range(8)]
                x=torch.cat([r['x'] for r in parts]);y=torch.cat([r['y'] for r in parts]);own=torch.stack([r['own'] for r in parts]).double().reshape(8,246)
                fx,fy=root_ranges(topo,mean,root)
                xx=torch.cat((x,x.mean(0,keepdim=True),fx));yy=torch.cat((y,y.mean(0,keepdim=True),fy))
                # First-occurrence deduplication keeps representative batch order.
                xy,inv=torch.unique(torch.cat((xx,yy),1),dim=0,return_inverse=True)
                first=torch.full((len(xy),),len(xx),dtype=torch.long);first.scatter_reduce_(0,inv,torch.arange(len(xx)),reduce='amin')
                order=first.argsort();rev=torch.empty_like(order);rev[order]=torch.arange(len(order));xy=xy[order];inv=rev[inv]
                before=time.perf_counter();ps,seconds=solve_replies(d,t,net,claim,xy[:,:246].to(d.device),xy[:,246:].to(d.device),updates)
                for T,pp in ps.items():
                    p=pp[inv].double();den=own.sum(0)
                    mixture=(p[:8]*own[:,:,None]).sum(0)/den[:,None].clamp_min(1e-300);mixture[den==0,0]=1
                    replies[f'eight_T{T}'][claim]=mixture
                    replies[f'mean_belief_T{T}'][claim]=p[8]
                    replies[f'final_opening_T{T}'][claim]=p[9]
                timings.append(dict(claim=claim,rows=len(xy),step_seconds=seconds,total_seconds=time.perf_counter()-before))
                if claim%8==0:event(kind='short_reply_progress',target=tag,history=str(h),claim=claim,last=68,elapsed=time.perf_counter()-start)
            row=dict(target=tag,history=str(h),metrics=audit_q(d,t,db,h,replies),seconds=time.perf_counter()-start,timings=timings)
            result.append(row);atomic_json(OUT/'short_reply_screen.json',result);event(kind='short_reply_history_complete',**{k:v for k,v in row.items() if k!='timings'})
        db.close();del inputs,lookup,topo,mean,meta;gc.collect()
    event(kind='short_reply_screen_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tags',default='HALF0,GSG,A011');p.add_argument('--histories',type=int,default=1)
    p.add_argument('--updates',default='16,64,256');p.add_argument('--wait-pid',type=int);main(p.parse_args())
