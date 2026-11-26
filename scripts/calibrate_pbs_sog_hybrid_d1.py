"""Calibrate the laboratory's actual-policy D1 on the frozen hybrid.

First compare conditional action values with the established tensor D1 path.
Then use the same integrated-hand, action-controlled scorer as search policies.
No policy fitting or attacker approximation is introduced.
"""
import argparse,gc,json,os,sys,time,traceback
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs55_runtime import Opponent55
from scripts.pbs_sog_evaluation import play
from scripts.pbs_sog_stable_d1 import StableActualD1 as ActualD1
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts import run_pbs_sog as old
from liars_poker.eval.gpu_sampled_best_response import TensorD1Evaluator
OUT=Path('artifacts/pbs_sog_learning_lab_20261121/evaluations/hybrid152_calibration_stableD1')


class HybridSeat:
    def __init__(self,hybrid,d,t,seat):
        self.hybrid=hybrid;self.seat=seat;self.search=SimpleNamespace(d=d,t=t)
    def tensor_probabilities(self,histories,actor):
        assert actor==self.seat
        return self.hybrid.tensor_probabilities(histories,actor)


@torch.no_grad()
def main(a):
    OUT.mkdir(parents=True,exist_ok=True);old.OUT=OUT;old.REPORT=OUT/'report.md'
    old.atomic(OUT/'recipe.json',dict(d1_numerics='normalized_earliest_tie_1e-12',games=a.games,seed=a.seed))
    d,t,c=setup();hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    hybrid.policy.device=d.device
    tensor=TensorD1Evaluator(hybrid.policy,inference_rows=16384,parent_chunk=4)
    for defender in (0,1):
        target=HybridSeat(hybrid,d,t,defender);attack=ActualD1(target)
        histories=([1,1<<12,1<<35,1|(1<<8)|(1<<30)] if defender==0
                   else [0,1|(1<<9),(1<<12)|(1<<35)])
        choices=attack.attack.choices(histories);pop=attack.attack.population
        for hi,h in enumerate(histories):
            hand=torch.arange(len(d),device=d.device)
            bits=d.new_tensor([[(h>>i)&1 for i in range(t.shape[-1])]]).expand(len(d),-1)
            r=torch.tensor(pop.reaches[h],device=d.device)
            belief=d.double()*r[None];belief/=belief.sum(1,keepdim=True).clamp_min(1e-300)
            expected=tensor.action_values(bits,hand,belief,1-defender)
            actual=torch.tensor(attack.attack.q[h],device=d.device)
            finite=expected.isfinite()&actual.isfinite()
            torch.testing.assert_close(actual[finite],expected[finite],rtol=2e-6,atol=2e-6)
            selected=expected.gather(1,torch.tensor(choices[hi],device=d.device)[:,None]).squeeze(1)
            assert float((expected.max(1).values-selected).max())<2e-6
        old.log(stage='tensor_parity',defender=defender,histories=len(histories),passed=True)
        del attack,target;gc.collect();torch.cuda.empty_cache()
    del tensor;gc.collect();torch.cuda.empty_cache()
    start=time.perf_counter();scores={}
    for seat in (0,1):
        target=HybridSeat(hybrid,d,t,seat);attack=ActualD1(target)
        players=[attack,attack];players[seat]=target
        controls=HybridRolloutControls(hybrid,t,counts=(256,),seed=110000+seat,inference_rows=16384)
        saved=[json.loads(s) for s in (OUT/'matches.jsonl').read_text().splitlines()] if (OUT/'matches.jsonl').exists() else []
        saved=[r for r in saved if r['seat']==seat];values=[r['controlled'] for r in saved]
        for i in range(len(values),a.games):
            rng=np.random.default_rng(a.seed-100000+seat*10000+i+50000000)
            controls.generator.manual_seed(a.seed-100000+seat*10000+i+70000000)
            record=play(d,t,players,rng,control=controls,tracked=seat);values.append(record['controlled'])
            with (OUT/'matches.jsonl').open('a') as f:f.write(json.dumps(dict(round=-1,opponent='D1',seat=seat,index=i,**record))+'\n')
            if (i+1)%32==0:old.log(stage='evaluation',seat=seat,completed=i+1,score=old.stats(values),seconds=time.perf_counter()-start)
        scores[f'P{seat+1}']=old.stats(values)
        del target,attack,players,controls;gc.collect();torch.cuda.empty_cache()
    result=dict(round=-1,opponent='D1',scores=scores,seconds=time.perf_counter()-start)
    with (OUT/'evaluations.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
    old.log(stage='complete',**result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--games',type=int,default=1024);p.add_argument('--seed',type=int,default=2026112103)
    try:main(p.parse_args())
    except Exception:old.log(stage='failed',error=traceback.format_exc());raise
