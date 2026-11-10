"""Matched local-search deployment comparisons; exact full BR of hidden mixtures."""
import argparse
import gc
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs18_core import Tree,game18
from scripts.pbs18_hidden import realization_contribution
from scripts.pbs18_search_audit import block_policy
from scripts.pbs18_value_v2 import load_value_model


@torch.no_grad()
def outcome_profile(tree,policy,depth):
    ones=policy.new_ones((1,tree.h))
    reach=tree.reaches(policy,ones,ones)
    result=[]
    for level in tree.levels:
        edges=level['calls'];nodes=tree.parent[edges];actor=level['actor']
        a=reach[0][:,nodes]*(policy[:,edges] if actor==0 else 1)
        b=reach[1][:,nodes]*(policy[:,edges] if actor==1 else 1)
        result.append(float(((a@tree.d)*b).sum()))
    ids=tree.levels[depth]['nodes'];ids=ids[tree.lasts[ids]<tree.k-1]
    mass=float(((reach[0][:,ids]@tree.d)*reach[1][:,ids]).sum())
    assert abs(sum(result)-1)<2e-5,sum(result)
    return dict(end_after_raises=result,first_neural_boundary_probability=mass)


@torch.no_grad()
def coverage(tree,policy,depth):
    answer={'self_play':outcome_profile(tree,policy,depth)}
    ones=policy.new_ones((1,tree.h));reach=tree.reaches(policy,ones,ones)
    for seat in (0,1):
        _,q=tree.backup(policy,reach,br=seat)
        q=q[seat]
        best=q.new_full((1,tree.n,tree.h),-torch.inf)
        best.scatter_reduce_(1,tree.parent[None,:,None].expand_as(q),q,reduce='amax',include_self=True)
        greedy=tree.normalize_strategy((q==best[:,tree.parent]).to(q.dtype))
        attacked=torch.where((tree.actors[tree.parent]==seat)[None,:,None],greedy,policy)
        answer[f'BR_P{seat+1}']=outcome_profile(tree,attacked,depth)
    return answer


def main(a):
    torch.set_num_threads(1);torch.manual_seed(501);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    d,t,c=game18('cuda');tree=Tree(d,t,-1,0);model=load_value_model(a.model,d,t,c)
    def log(row):
        row=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**row)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    summary=[]
    for depth in a.depths:
        small=Tree(d,t,-1,0,depth=depth)
        structure=dict(nodes=small.n,edges=small.e,neural_leaves=len(small.boundary))
        del small
        for mode in a.modes:
            tag=f'd{depth}_{mode}_{a.updates}';target=out/f'{tag}.pt';report=out/f'{tag}.json'
            if report.exists():summary.append(json.loads(report.read_text()));continue
            sampled=mode.endswith('_sample')
            receding=mode.startswith('receding_')
            seeds=a.seeds if sampled else 1
            start=time.perf_counter();total=torch.zeros_like(tree.uniform);scores=[]
            log(dict(kind='start',tag=tag,model=a.model,seeds=seeds,structure=structure))
            for begin in range(0,seeds,a.seed_batch):
                count=min(a.seed_batch,seeds-begin);x=d.new_full((count,10),.1)
                last_progress=[time.monotonic()]
                def progress(row):
                    if time.monotonic()-last_progress[0]>20:
                        log(dict(kind='solve_progress',tag=tag,seed_begin=begin,**row));last_progress[0]=time.monotonic()
                pi=block_policy(tree,model,x,x,updates=a.updates,depth=depth,exact_tail=a.exact_tail,
                    seed=9731+1009*begin,mode='sample' if sampled else 'average',
                    replan_every=1 if receding else depth,
                    batch=a.solve_batch,max_local_nodes=a.max_local_nodes,progress=progress)
                contribution=realization_contribution(tree,pi)
                for i in range(count):
                    total.add_(contribution[i:i+1]);n=begin+i+1
                    if n==seeds or n in (8,16,32,64,128):
                        mixed=tree.normalize_strategy(total);xx=d.new_full((1,10),.1)
                        ev=tree.evaluate(mixed,xx,xx)
                        row=dict(tag=tag,seeds=n,seconds=time.perf_counter()-start,
                            **{k:float(ev[k][0]) for k in ('gap_percent','p1_win','p2_win')})
                        scores.append(row);log(dict(kind='score',**row))
                del pi,contribution;gc.collect();torch.cuda.empty_cache()
            policy=tree.normalize_strategy(total)
            result=dict(**scores[-1],model=a.model,depth=depth,updates=a.updates,mode=mode,
                exact_tail=a.exact_tail,structure=structure,seed_scores=scores)
            torch.save(dict(policy=policy.cpu(),result=scores[-1]),target)
            result['coverage']=coverage(tree,policy,depth)
            report.write_text(json.dumps(result,indent=2));summary.append(result)
            (out/'summary.json').write_text(json.dumps(summary,indent=2))
            log(dict(kind='complete_case',tag=tag,coverage=result['coverage']))
            del total,policy;gc.collect();torch.cuda.empty_cache()
    log(dict(kind='complete'))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',default='artifacts/pbs18_20261103/capacity_rich/model.pt')
    ap.add_argument('--out',default='artifacts/pbs18_20261103/deployment_comparison')
    ap.add_argument('--depths',type=int,nargs='+',default=[4,6])
    ap.add_argument('--modes',nargs='+',choices=['block_average','receding_average','block_sample','receding_sample'],
                    default=['block_average','receding_average','block_sample'])
    ap.add_argument('--updates',type=int,default=256)
    ap.add_argument('--exact-tail',type=int,default=4)
    ap.add_argument('--seeds',type=int,default=64)
    ap.add_argument('--seed-batch',type=int,default=8)
    ap.add_argument('--max-local-nodes',type=int,default=150000)
    ap.add_argument('--solve-batch',type=int,default=2048)
    main(ap.parse_args())
