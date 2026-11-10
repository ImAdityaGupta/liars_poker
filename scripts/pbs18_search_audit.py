"""Isolated PBS search/handoff audit. Does not alter the original experiment."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs18_core import Tree, ValueNet, game18, normalize
from scripts.pbs18_hidden import realization_contribution
from scripts.run_pbs18 import repeated_policy


@torch.no_grad()
def block_policy(tree, model, x, y, updates=64, depth=2, seed=9731,
                 batch=2048, exact_tail=4, terminal_average=True, mode='sample',
                 collector=None,observe_every=None,solver='cfr_plus',initial_block=None,
                 replan_every=None,max_local_nodes=None,progress=None,fixed_boundary=False,
                 action_smoothing=.0001):
    """Deploy local blocks, or explicitly request replanning after each action.

    Each batch row is an independent private-seed policy. Belief likelihoods
    are propagated using that same local strategy. Exact terminal subgames can
    use their average policy directly: they have no neural handoff to sample.
    replan_every=1 is an intentionally unguarded diagnostic, not safe ReBeL
    deployment. It replaces interior policies under assumed posterior ranges.
    """
    stride=depth if replan_every is None else replan_every
    if not 0<=action_smoothing<=1:raise ValueError('Invalid action smoothing')
    if stride not in (1,depth):raise ValueError('Replan after one action or the whole block')
    if initial_block is not None and stride!=depth:raise ValueError('Initial block requires block deployment')
    p=tree.uniform.expand(len(x),-1,-1).clone()
    if solver=='cfr_avg' and mode=='sample':raise ValueError('CFR-AVG experiment supports average deployment only')
    reaches=[p.new_zeros((len(x),tree.n,tree.h)) for _ in (0,1)]
    reaches[0][:,0]=x;reaches[1][:,0]=y
    covered=torch.zeros(tree.n,device=tree.device,dtype=torch.bool)
    masks=torch.tensor(tree.masks,device=tree.device)
    inverse=torch.empty(1<<tree.remaining,device=tree.device,dtype=torch.long)
    inverse[masks]=torch.arange(tree.n,device=tree.device)
    rng=np.random.default_rng(seed)
    for level_id, level in enumerate(tree.levels):
        if level_id%stride==0:
            active=level['nodes'][~covered[level['nodes']]]
            for last in tree.lasts[active].unique().tolist():
                if last==tree.k-1:continue
                nodes=active[tree.lasts[active]==last]
                search_depth=depth-level_id%depth if fixed_boundary else depth
                small=Tree(tree.d,tree.t,last,level['actor'],
                           depth=None if tree.k-last-1<=exact_tail else search_depth)
                local_masks=torch.tensor(small.masks,device=tree.device)
                global_nodes=inverse[masks[nodes,None] | (local_masks[None] << (last-tree.last))]
                # Local edges are contiguous within each local node.
                edge_delta=torch.arange(small.e,device=tree.device)-small.offsets[small.parent]
                edges=tree.offsets[global_nodes[:,small.parent]]+edge_delta[None]
                selected=(small.parent==0).nonzero().flatten() if stride==1 else torch.arange(small.e,device=tree.device)
                edges=edges[:,selected]
                covered[global_nodes[:,torch.unique(small.parent[selected])].flatten()]=True
                xx=normalize(reaches[0][:,nodes].reshape(-1,tree.h))
                yy=normalize(reaches[1][:,nodes].reshape(-1,tree.h))
                xx=torch.where(xx.sum(1,keepdim=True)>0,xx,torch.full_like(xx,1/tree.h))
                yy=torch.where(yy.sum(1,keepdim=True)>0,yy,torch.full_like(yy,1/tree.h))
                result=[]
                sample=mode=='sample' and (len(small.boundary)>0 or not terminal_average)
                draws=rng.choice(np.arange(1,updates+1),size=len(xx),
                    p=np.arange(1,updates+1)/(updates*(updates+1)/2)) if sample else None
                local_batch=batch if max_local_nodes is None else min(batch,max(1,max_local_nodes//small.n))
                for begin in range(0,len(xx),local_batch):
                    end=begin+local_batch
                    observer=None if collector is None or not collector.wants(small) else lambda it,pp,rr:collector.observe(small,rr,it)
                    if initial_block is not None and level_id==0:
                        assert len(nodes)==1 and initial_block.shape==(len(x),small.e,tree.h)
                        solved=dict(policy=initial_block[begin:end],sampled_policy=initial_block[begin:end])
                    elif solver=='cfr_avg':
                        from scripts.pbs18_cfr_avg import solve_cfr_avg
                        solved=solve_cfr_avg(small,xx[begin:end],yy[begin:end],updates,
                            model,observer=observer,observe_every=max(1,updates//4) if observe_every is None else observe_every)
                    else:
                        solved=small.solve(xx[begin:end],yy[begin:end],updates=updates,
                            model=model if len(small.boundary) else None,
                            sample_iterations=None if draws is None else draws[begin:end],
                            compute_values=False,evaluate_result=False,observer=observer,
                            graph=getattr(model,'supports_cuda_graph',True),
                            observe_every=max(1,updates//4) if observe_every is None else observe_every)
                    result.append((solved['sampled_policy'] if sample else solved['policy'])[:,selected])
                chosen=torch.cat(result).reshape(len(x),len(nodes)*len(selected),tree.h)
                p[:,edges.flatten()]=(1-action_smoothing)*chosen+action_smoothing*small.uniform[:,selected].repeat(1,len(nodes),1)
                if progress is not None:progress(dict(level=level_id,last=last,roots=len(xx),local_nodes=small.n,batch=local_batch))
                del small,solved,result,chosen
        ed=level['raises'];par=tree.parent[ed];ch=tree.child[ed]
        for seat in (0,1):
            reaches[seat][:,ch]=reaches[seat][:,par]*(p[:,ed] if level['actor']==seat else 1)
    return p


def main(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(501)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    d,t,c=game18('cuda')
    from scripts.pbs18_value_v2 import load_value_model
    net=load_value_model(a.model,d,t,c)
    if a.valid_ranges:
        from scripts.pbs18_value_v2 import ValidRangeWrapper
        net=ValidRangeWrapper(net)
    if a.zero_values:
        class ZeroValues:
            def __call__(self,last,x,y,actor):return torch.zeros_like(x),torch.zeros_like(y)
        net=ZeroValues()
    tree=Tree(d,t,-1,0)
    def log(row):
        print(json.dumps(row),flush=True)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    configs=[('receding_average',64,1)]+[('block_average',u,1) for u in a.updates]+[('block_sample',a.sample_updates,a.seeds)]
    if a.only:configs=[z for z in configs if z[0]==a.only]
    for mode,updates,seeds in configs:
        target=out/f'{mode}_{updates}.pt'
        if target.exists():continue
        start=time.perf_counter();total=torch.zeros_like(tree.uniform);all_scores=[]
        for begin in range(0,seeds,a.seed_batch):
            count=min(a.seed_batch,seeds-begin);x=d.new_full((count,10),.1)
            if mode=='receding_average':
                pi=repeated_policy(tree,net,x,x,updates=updates,depth=2,seed=None,batch=2048,exact_tail=4)
            else:
                pi=block_policy(tree,net,x,x,updates=updates,seed=9731+1009*begin,depth=a.depth,exact_tail=a.exact_tail,
                    mode='sample' if mode=='block_sample' else 'average',solver=a.solver)
            contrib=realization_contribution(tree,pi)
            for i in range(count):
                total.add_(contrib[i:i+1]);n=begin+i+1
                if n==seeds or n in (1,2,4,8,16,32,64,128):
                    mixed=tree.normalize_strategy(total);xx=d.new_full((1,10),.1)
                    ev=tree.evaluate(mixed,xx,xx)
                    row=dict(mode=mode,updates=updates,seeds=n,seconds=time.perf_counter()-start,solver=a.solver,
                        gap_percent=float(ev['gap_percent'][0]),p1_win=float(ev['p1_win'][0]),p2_win=float(ev['p2_win'][0]))
                    all_scores.append(row);log(row)
            del pi,contrib;gc.collect();torch.cuda.empty_cache()
        torch.save(dict(policy=tree.normalize_strategy(total).cpu(),result=all_scores[-1]),target)
    log(dict(kind='complete'))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',default='artifacts/pbs18_20261103/iterative/round03/model.pt')
    ap.add_argument('--out',default='artifacts/pbs18_20261103/audit')
    ap.add_argument('--seeds',type=int,default=32);ap.add_argument('--seed-batch',type=int,default=8)
    ap.add_argument('--only',default='')
    ap.add_argument('--valid-ranges',action='store_true')
    ap.add_argument('--depth',type=int,default=2);ap.add_argument('--exact-tail',type=int,default=4)
    ap.add_argument('--updates',type=int,nargs='+',default=[64,256])
    ap.add_argument('--zero-values',action='store_true')
    ap.add_argument('--sample-updates',type=int,default=64)
    ap.add_argument('--solver',choices=['cfr_plus','cfr_avg'],default='cfr_plus')
    main(ap.parse_args())
