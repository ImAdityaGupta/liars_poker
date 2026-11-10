"""Exact attack of a finite hidden-seed search policy, reusing existing models."""
import argparse
import os
from pathlib import Path
import sys
import time
import traceback
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs18_core import Tree,ValueNet,game18
from scripts.pbs18_hidden import realization_contribution
from scripts.run_pbs18 import repeated_policy,record,write


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);source=Path(a.source)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    d,t,c=game18('cuda');tree=Tree(d,t,-1,0)
    x=torch.full((1,tree.h),1/tree.h,device='cuda');y=x.clone()
    results=[]
    for name in ('direct_heads','centred_residual'):
        saved=torch.load(source/f'{name}.pt',map_location='cuda',weights_only=True)
        net=ValueNet(d,t,c,width=saved['width'],residual=saved['residual']).cuda()
        net.load_state_dict(saved['model']);net.eval()
        total=torch.zeros_like(tree.uniform);seed_scores=[]
        for i in range(a.seeds):
            seed=731+i*1009;start=time.perf_counter()
            record(out,'seed_started',architecture=name,seed=seed,number=i+1,total=a.seeds)
            cached=source/f'{name}_whole_{a.updates}.pt' if i==0 else out/f'{name}_{a.updates}_seed{seed}.pt'
            if cached.exists():
                policy=torch.load(cached,map_location='cuda',weights_only=True)['policy']
            else:
                policy=repeated_policy(tree,net,x,y,updates=a.updates,depth=2,seed=seed,batch=2048)
                torch.save(dict(policy=policy.cpu(),seed=seed,updates=a.updates),cached)
            ev=tree.evaluate(policy,x,y)
            seed_scores.append({k:float(ev[k][0]) for k in ('gap_percent','p1_win','p2_win')})
            total.add_(realization_contribution(tree,policy))
            mixed=tree.normalize_strategy(total);hidden=tree.evaluate(mixed,x,y)
            row=dict(architecture=name,seeds=i+1,updates=a.updates,seconds=time.perf_counter()-start,
                     **{k:float(hidden[k][0]) for k in ('gap_percent','p1_win','p2_win')},
                     revealed_seed_mean_gap=sum(v['gap_percent'] for v in seed_scores)/(i+1),
                     definition='exact full BR of independent private uniform seed mixtures; finite seed population')
            for k in ('p1_win','p2_win'):
                assert row[k]>=sum(v[k] for v in seed_scores)/(i+1)-.001
            results.append(row);record(out,'hidden_evaluation',**row);write(out/'results.json',results)
            if i+1 in (1,2,4,8,a.seeds):
                torch.save(dict(policy=mixed.cpu(),result=row),out/f'{name}_{a.updates}_hidden{i+1}.pt')
    record(out,'complete',results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seeds',type=int,default=8);p.add_argument('--updates',type=int,default=32)
    a=p.parse_args()
    try:main(a)
    except Exception:
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
        record(out,'failed',error=traceback.format_exc());raise
