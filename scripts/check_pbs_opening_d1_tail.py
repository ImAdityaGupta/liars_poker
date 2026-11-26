"""Finite actual-play test of optimized P1 opening then receding D1 vs C4 P2.

Opening actions optimize exact forced-CALL leaves. The played continuation is
actual D1 against C4, so this is a surrogate-optimized attack, NOT an exactly
optimized early+D1 response. Fresh match scoring supplies the actual value.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import torch
from scripts.benchmark_pbs_cached_opening_attack import load,FIVE,OUT
from scripts.control_pbs_leaf_study import atomic,utc
from scripts.run_pbs_five_search import setup
from scripts.pbs_sog_committed import CommittedPolicy
from scripts.pbs_sog_fast_choice import FastExplicitChoiceSearch
from scripts.pbs_sog_stable_d1 import StableActualD1
from scripts.pbs_sog_evaluation import play
from scripts.pbs55_runtime import Opponent55
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.run_pbs_sog import stats


class PrefixThenD1:
    def __init__(self,saved,target):
        assert saved['defender']==1
        self.index={h:i for i,h in enumerate(saved['histories'])}
        self.actions=saved['actions'].to(target.search.d.device)
        self.tail=StableActualD1(target);self.k=target.search.t.shape[-1]
    def tensor_probabilities(self,histories,actor):
        assert actor==0
        rows=[]
        for h in histories:
            if h in self.index:
                a=self.actions[self.index[h]].long()
                rows.append(torch.nn.functional.one_hot(a,self.k+1).float())
            else:rows.append(self.tail.tensor_probabilities([h],actor)[0])
        return torch.stack(rows)


@torch.no_grad()
def main(a):
    folder=OUT/'c4_p2_prefix_then_d1';folder.mkdir(exist_ok=True)
    d,t,c,net=setup()
    plan=load(FIVE/'openings/opening4ply_plus1m',full=True)
    target=CommittedPolicy(FastExplicitChoiceSearch(d,t,net,updates=512,extra_edges=4096),1,plan.block(1),max_blocks=256)
    saved=torch.load(OUT/'opening4ply_plus1m_p2_restricted.pt',weights_only=False,map_location='cpu')
    attacker=PrefixThenD1(saved,target)
    hybrid=Opponent55(ROOT/'artifacts/reference_hybrid152k/average_policy')
    controls=HybridRolloutControls(hybrid,t,counts=(256,),seed=2026112400,inference_rows=16384)
    rows=[]
    for path in sorted((folder/'records').glob('*.json')):rows.append(json.loads(path.read_text()))
    assert [r['index'] for r in rows]==list(range(len(rows)))
    for i in range(len(rows),a.games):
        seed=2026112400+1000003+i*1009
        controls.generator.manual_seed(seed+70000000)
        before=target.solves;started=time.perf_counter()
        r=play(d,t,[attacker,target],np.random.default_rng(seed),control=controls,tracked=1)
        r.update(index=i,seed=seed,seconds=time.perf_counter()-started,new_solves=target.solves-before)
        atomic(folder/'records'/f'{i:07d}.json',r);rows.append(r)
        base=[json.loads((FIVE/'c4_uniform4_plus1m/records'/f'p2_{j:07d}.json').read_text()) for j in range(len(rows))]
        result=dict(stage='evaluating' if len(rows)<a.games else 'complete',utc=utc(),completed=len(rows),requested=a.games,
            defender='C4_P2',attacker='exact_restricted_opening_then_actual_D1',
            target_win=stats([v['controlled'] for v in rows]),baseline_d1=stats([v['controlled'] for v in base]),
            # Positive means the new attack increased attacker wins.
            attack_gain=stats([b['controlled']-v['controlled'] for b,v in zip(base,rows)]),
            seconds=sum(v['seconds'] for v in rows),new_solves=sum(v['new_solves'] for v in rows))
        atomic(folder/'result.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--games',type=int,default=32);main(p.parse_args())
