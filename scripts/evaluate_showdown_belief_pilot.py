"""Fresh, paired D1 scores for saved search-policy pilot networks."""
import argparse
from pathlib import Path
import sys
import time
import json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.showdown_belief_search import load_search_policy,search,normalize
from scripts.run_showdown_belief_pilot import SearchEvaluator
from scripts.showdown_four_meta_core import write_json
from liars_poker.eval.gpu_sampled_best_response import counter_uniforms


def stats(z):
    m=float(z.mean());c=float(1.96*z.std(ddof=1)/np.sqrt(len(z)))
    return dict(win=m,low=m-c,high=m+c,games=len(z))


def main(a):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    out={}
    for name in a.policies:
        games=a.games
        g,model,policy=load_search_policy(a.output/(name+'.pt'),batch=16)
        evaluator=SearchEvaluator(g,policy,timeout=300);rows={}
        for seat in (0,1):
            draws=counter_uniforms(2026110209,0,games,g.k+2,seat)
            hands=np.searchsorted(g.hand_cdf[seat].cpu().numpy(),draws[:,0])
            start=time.perf_counter()
            with torch.no_grad():
                z=1-evaluator.play_draws(hands,draws[:,1:],seat)
                base=1-g.play_draws(hands,draws[:,1:],seat)
            rows[str(1-seat)]=dict(search=stats(z),baseline=stats(base),paired_difference=stats(z-base),
                                  seconds=time.perf_counter()-start,searched_roots=policy.solved)
            np.savez(a.output/f'{name}_d1_seat{1-seat}.npz',search=z,baseline=base)
            print(json.dumps(dict(policy=name,defender=1-seat,**rows[str(1-seat)])),flush=True)
            out[name]=rows;write_json(a.output/'precise_scores.json',out)
        del evaluator,policy,model,g
        torch.cuda.empty_cache()
    diagnostic={}
    for name in ('bootstrap','latest'):
        g,model,policy=load_search_policy(a.output/(name+'.pt'),batch=16)
        h=torch.zeros(1,g.k,device=g.device)
        x=torch.ones(1,len(g.hands[0]),device=g.device);y=torch.ones(1,len(g.hands[1]),device=g.device)
        with torch.no_grad():
            base=g.probabilities(h,0).float()
            p,v=search(model.deal,model.truth,h,normalize(x),normalize(y),0,model,updates=16,initial=base)
            mix=(p[0]*model.deal.sum(1)[:,None]).sum(0)
            expected=[float((v[0][0]*model.deal.sum(1)).sum()),float((v[1][0]*model.deal.sum(0)).sum())]
            top=mix.topk(8)
            diagnostic[name]=dict(search_predicted_root_utilities=expected,zero_sum_residual=sum(expected),
                top_opening_actions=[dict(action=int(i),probability=float(w)) for i,w in zip(top.indices,top.values)])
    write_json(a.output/'opening_diagnostic.json',diagnostic);print(json.dumps(diagnostic),flush=True)


if __name__=='__main__':
    import fcntl
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--games',type=int,default=64)
    p.add_argument('--policies',nargs='+',default=['bootstrap']);a=p.parse_args()
    with (a.root/'rotation_owner.lock').open('a') as l1,(a.root/'owner.lock').open('a') as l2,(a.root.parent/'showdown_rank6_rotation_20261028/owner.lock').open('a') as l3:
        for lock in (l1,l2,l3):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(a)
