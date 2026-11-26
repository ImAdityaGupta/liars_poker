"""Production-size handoff and actual-policy attacker gates before launch."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import gc
import json
import time
import numpy as np
import torch
from scripts.run_pbs_five_search import setup,clean
from scripts.run_pbs_large_overnight import OUT,SMOKE,recipe,opening_telemetry
from scripts.control_pbs_leaf_study import atomic,utc
from scripts import run_pbs_c4_hybrid as loader
from scripts.pbs_large_search import LargeChoiceSearch
from scripts.pbs_sog_committed import CommittedPolicy
from scripts.pbs_sog_stable_d1 import StableActualD1
from scripts.pbs_minraise_d1 import MinRaiseD1
from scripts.pbs_sog_evaluation import play

@torch.no_grad()
def main():
    started=time.perf_counter();torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    OUT.mkdir(parents=True,exist_ok=True)
    recipe()  # All source files and seed checkpoint identity must exist.
    d,t,c,net=setup()
    from scripts.pbs_large_choice import LargeChoiceEngine
    from scripts.pbs_large_tree import LargeTree
    e=LargeChoiceEngine(LargeTree(69,-1,0,'cuda',2),d,t,net=net,graph=True)
    u=d.new_full((1,len(d)),1/len(d));e.compile(u,u);e.advance(8)
    telemetry=opening_telemetry(e)
    assert abs(sum(telemetry['average']['categories'].values())-100)<1e-4
    assert len(telemetry['current']['claim_percent'])==69
    json.dumps(telemetry,allow_nan=False)
    e.close();del e;clean()
    print(json.dumps(dict(stage='telemetry_passed',**telemetry)),flush=True)
    loader.OUT=OUT
    ident=json.loads((SMOKE/'plan/complete.json').read_text())['identity']
    plan=loader.native_plan(SMOKE/'plan',ident)
    def progress(row):
        print(json.dumps(dict(stage='smoke_later_solve',**row)),flush=True)
    search=LargeChoiceSearch(d,t,net,updates=1024,passes=4,extra_edges=65536,progress=progress)
    policies=[CommittedPolicy(search,s,plan.block(s),max_blocks=8) for s in (0,1)]
    checks=[]
    for seat,p in enumerate(policies):
        # Exercise a genuinely uncovered, early-claim history: expensive branch,
        # full 64k later budget, protected root, and both handoff orientations.
        hs=[h for h,n in plan.index.items() if int(plan.degrees[n])==0 and
            h.bit_length()<t.shape[-1]-12 and h.bit_count()%2==seat and h.bit_count()>0]
        if not hs:
            # Four/even-ply frontiers have only actor P1. P2's first uncovered
            # decision is after an opponent raise from such a frontier.
            hs=[h|(1<<h.bit_length()) for h,n in plan.index.items() if int(plan.degrees[n])==0
                and h.bit_length()<t.shape[-1]-13 and (h.bit_count()+1)%2==seat]
        h=min(hs,key=lambda v:(v.bit_length(),v))
        began=time.perf_counter()
        rows=p.tensor_probabilities([h],seat)
        torch.testing.assert_close(rows.sum(-1),torch.ones_like(rows.sum(-1)),rtol=2e-5,atol=2e-6)
        assert torch.isfinite(rows).all() and rows.min()>=0
        assert (rows[:,:,1:h.bit_length()+1]==0).all()
        before=p.solves
        torch.testing.assert_close(rows,p.tensor_probabilities([h],seat),rtol=0,atol=0)
        assert p.solves==before
        checks.append(dict(seat=seat,history=str(h),solves=p.solves,seconds=time.perf_counter()-began))
        print(json.dumps(dict(stage='handoff_passed',**checks[-1])),flush=True)
    games=[]
    for seat,p in enumerate(policies):
        d1=StableActualD1(p)
        attacker=MinRaiseD1(p,2,base=d1)
        players=[attacker,attacker];players[seat]=p
        row=play(d,t,players,np.random.default_rng(2026112400+seat*1000003),tracked=seat)
        assert np.isfinite(row['score']) and 0<=row['score']<=1
        games.append(dict(seat=seat,**row))
        print(json.dumps(dict(stage='game_passed',**games[-1])),flush=True)
    atomic(OUT/'integration_gate.json',dict(passed=True,utc=utc(),checks=checks,games=games,
        seconds=time.perf_counter()-started,telemetry_passed=True,peak_gib=torch.cuda.max_memory_allocated()/2**30,
        recipe=recipe()))
    print(json.dumps(dict(passed=True,seconds=time.perf_counter()-started)),flush=True)

if __name__=='__main__':main()
