"""Profile one actual suffix resolve and validate faster regret transfer."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import cProfile
import gc
import json
from pathlib import Path
import pstats
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import torch
from scripts.run_pbs_five_search import setup,transfer_fast
from scripts.benchmark_pbs_cached_opening_attack import load,FIVE
from scripts.control_pbs_leaf_study import atomic
from scripts.pbs_sog_committed import CommittedPolicy
from scripts.pbs_sog_fast_choice import FastExplicitChoiceSearch
from scripts.pbs_sog_stable_d1 import StableActualD1
from scripts import pbs_sog


class FastTransferSearch(FastExplicitChoiceSearch):
    def solve(self,*args,**kw):
        old=pbs_sog.transfer_growth;pbs_sog.transfer_growth=transfer_fast
        try:return super().solve(*args,**kw)
        finally:pbs_sog.transfer_growth=old


@torch.no_grad()
def main():
    torch.set_num_threads(4);d,t,c,net=setup();plan=load(FIVE/'openings/opening4ply_plus1m',full=True)
    folder=FIVE/'continuation_attack';results=[];old_rows=None
    for fast in (False,True):
        target=CommittedPolicy((FastTransferSearch if fast else FastExplicitChoiceSearch)(d,t,net,updates=512,extra_edges=4096),1,plan.block(1),max_blocks=256)
        attacker=StableActualD1(target);profile=cProfile.Profile();profile.enable();begin=time.perf_counter()
        actions=attacker.tensor_probabilities([6293536],0).cpu()
        torch.cuda.synchronize();seconds=time.perf_counter()-begin;profile.disable()
        prof=folder/f'runtime_{fast}.prof';profile.dump_stats(str(prof))
        with (folder/f'runtime_{fast}.txt').open('w') as f:pstats.Stats(profile,stream=f).sort_stats('cumtime').print_stats(35)
        rows={h:p.copy() for h,p in attacker.attack.population.probs.items()}
        result=dict(fast=fast,seconds=seconds,solves=target.solves,search_seconds=target.seconds,
                    blocks=[b.metrics for b in target.blocks.values()])
        if old_rows is not None:
            err=max(float(abs(p-old_rows[h]).max()) for h,p in rows.items())
            result['max_policy_difference']=err
            assert err<2e-6,err
            assert torch.equal(actions,old_actions),'D1 choice changed'
        else:old_rows,old_actions=rows,actions
        results.append(result);atomic(folder/'runtime.json',results);print(json.dumps(result),flush=True)
        del target,attacker;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
