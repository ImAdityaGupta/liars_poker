"""GPU correctness checks and high-side throughput sweep, on the rented VM."""
import argparse,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.run_cfr69_neural_suffix import recipe,attach
from liars_poker.training.cfr_plus_69 import make_trainer
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from scripts.cfr69_r_policy import RPolicy
from scripts.cfr69_neural_suffix_policy import SuffixPolicy,responder
from scripts.compare_cfr69_q_r_policies import fixed_m
from liars_poker.training.average_policy_refit import atomic_json


def main():
    ap=argparse.ArgumentParser()
    for n in ('b','m','r','out'):ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    config=recipe(capacity=1000000);config.update(regret_train_steps=2,strategy_train_steps=2)
    trainer=make_trainer(config);engine=attach(trainer,a.b,a.m,a.r)
    ref=RPolicy(a.b,a.r);m=fixed_m(a.m,69)
    prefix=trainer.frozen_prefix
    rng=np.random.default_rng(101)
    checks=[]
    for depth in range(4):
        claims=np.sort(np.stack([rng.choice(69,depth,replace=False) for _ in range(2048)]),1) if depth else np.empty((2048,0),int)
        hist=torch.zeros((2048,69),device='cuda')
        for j in range(depth):hist[torch.arange(2048,device='cuda'),torch.as_tensor(claims[:,j],device='cuda')]=1
        hand=torch.as_tensor(rng.integers(126,size=2048),device='cuda');last=torch.as_tensor(claims[:,-1] if depth else np.full(2048,-1),device='cuda')
        actual=prefix.probs_ids(hist,hand,depth)
        expected=(torch.cat((torch.zeros((2048,1),device='cuda'),m['opening'][hand]),1) if depth==0 else
                  m['response'][m['index'][torch.as_tensor(claims[:,0],device='cuda'),last],hand] if depth==2 else ref.probs(hist,last,hand,depth))
        assert torch.allclose(actual,expected,atol=1e-7)
        assert torch.allclose(actual.sum(1),torch.ones(2048,device='cuda'),atol=2e-5)
        features=torch.cat((engine.hand_features[hand],hist),1)
        assert torch.equal(actual,prefix.probs(features,depth))
        checks.append(dict(depth=depth,max_error=float((actual-expected).abs().max())))
    composite=SuffixPolicy(a.b,a.m,a.r);br=responder(composite)
    # Reach must include the modified opening and later prefix, not B's ranges.
    hid=(1<<1)|(1<<5)|(1<<10)|(1<<20)
    br._fetch([0,1<<1,(1<<1)|(1<<5),(1<<1)|(1<<5)|(1<<10)])
    for seat in (0,1):
        expected=np.ones(126);previous=0
        for depth,claim in enumerate([1,5,10,20]):
            if depth%2!=seat:expected*=composite.probabilities_for_hid(previous)[:,claim+1]
            previous|=1<<claim
        assert np.allclose(expected,br._reach(hid,seat),atol=1e-10)
    del composite,br,ref,m;gc.collect();torch.cuda.empty_cache()
    trainer.iteration=1;tr=GPUDeepCFRPlusTraverser(trainer)
    for p in (0,1):
        result=tr.run_traversals(p,512,profile=True)
        assert all(row['regret_records']==0 and row['strategy_records']==0 for row in result['depth_profile'] if row['depth']<4)
    for buffers in (trainer.regret_buffers,trainer.strategy_buffers):
        for b in buffers:
            if b.size:assert bool((b.features[:b.size,6:].sum(1)>=4).all())
    atomic_json(a.out/'checks.json',dict(status='passed',prefix=checks,reach_check=True,no_prefix_records=True))
    trainer.iteration=2
    # Seed the benchmark with B-like action preferences. Zero networks would
    # unrealistically traverse a uniform, much larger tree.
    trainer.iteration=1
    results=[]
    for batch in (16384,32768,65536,131072):
        for seat in (0,1):
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            try:
                started=time.perf_counter()
                for rep in range(2):res=tr.run_traversals(seat,batch,commit_records=False)
                torch.cuda.synchronize();elapsed=(time.perf_counter()-started)/2
                row=dict(batch=batch,seat=seat,seconds=elapsed,roots_per_s=batch/elapsed,
                    edges=res['sampled_claim_edges'],gib=torch.cuda.max_memory_allocated()/1024**3)
                results.append(row);print(json.dumps(row),flush=True)
            except torch.cuda.OutOfMemoryError:
                results.append(dict(batch=batch,seat=seat,oom=True));gc.collect();torch.cuda.empty_cache()
            atomic_json(a.out/'sweep.json',dict(results=results))
    print('CHECKS PASSED',flush=True)


if __name__=='__main__':main()
