"""Validate compact suffix indexing/reset, and time the actual leaf service."""
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from scripts.control_pbs_range_iterative import OUT, atomic, utc


def main():
    import torch
    from scripts.benchmark_pbs_block_d1 import setup
    from scripts.pbs_sog_iterative_continuation import IterativeWorkspace
    from scripts.pbs_last_claim_batched import BatchedRangeGames, backward_belief_policy
    from scripts.benchmark_pbs_range_iterative import event
    d,t,c=setup()
    bank=torch.load(OUT.parent/'range_leaf_20261123/frontier_bank.pt',map_location=d.device,weights_only=False)
    prior=torch.load(ROOT/'artifacts/pbs55_baselines_20261110/backward_baseline.pt',map_location=d.device,weights_only=False)['policy']
    ref=prior[None].expand(2,-1,-1,-1).contiguous();results=[]
    with torch.no_grad():
        for start in (1,16,32,48,64):
            ids=torch.where((bank['states']>=max(start,2))&(bank['states']<min(start+16,t.shape[-1]+1)))[0]
            ids=ids[torch.linspace(0,len(ids)-1,4,device=d.device).long()]
            states=bank['states'][ids];x=bank['x'][ids];y=bank['y'][ids]
            w=IterativeWorkspace(d,t,ref,4,start,updates=128)
            g=BatchedRangeGames(d,t,4,start_state=start,initial_policy=ref)
            curves=[];matrices={}
            for budget in (32,64,128,256):
                w.updates=budget
                tic=time.perf_counter();m=w.run(states,0,x,y).clone();torch.cuda.synchronize()
                seconds=time.perf_counter()-tic
                p=w.learner.average();v=w.game.evaluate(p);grad,mass,_=w.game.derivatives(p,v)
                gain=(grad.masked_fill(~w.game.legal[None,None,:,None],-torch.inf).amax(-1)-(grad*p).sum(-1)).sum(-1)
                curves.append(dict(updates=budget,seconds_per_PBS=seconds/4,
                    one_node_gain_win_pp=(50*gain.amax(-1).mean(0)).tolist()))
                matrices[budget]=m.cpu()
            # Compare with full-state exact payoff evaluation of the SAME policy.
            full=g.uniform();columns=torch.cat((states.new_zeros(1),torch.arange(start,t.shape[-1]+1,device=d.device)))
            full[:,:,start:,:,columns]=p[:,:,1:]
            g.configure(states,torch.zeros_like(states),x,y)
            exact=g.evaluate(full)[g.ids,g.actors,g.states]
            torch.testing.assert_close(m,exact,rtol=2e-5,atol=2e-6)
            first=m.clone()
            w.run(states,1,y,x)
            again=w.run(states,0,x,y).clone()
            torch.testing.assert_close(again,first,rtol=0,atol=0)
            weights=g.joint.cpu()
            for row in curves:
                row['weighted_pair_RMSE_vs256']=float(((matrices[row['updates']]-matrices[256]).square()*weights).sum((1,2)).mean().sqrt())
            result=dict(start=start,curves=curves,exact_payoff_max_error=float((m-exact).abs().max()),
                        repeat_reset_bit_exact=True,compact_states=w.game.k+1,peak_gib=torch.cuda.max_memory_allocated()/2**30)
            results.append(result);event(stage='workspace_validated',**result)
            del w,g,full,exact,p,v,grad,mass,m,again
            __import__('gc').collect();torch.cuda.empty_cache()
    atomic(OUT/'workspace_validation.json',dict(utc=utc(),results=results,selected_batch=4,selected_updates=128))


if __name__=='__main__':main()
