"""Check the one-seat prefix, responder ranges and full-capacity GPU batches."""
import argparse
import gc
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from liars_poker.training.cfr_plus_69 import make_trainer
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from liars_poker.training.average_policy_refit import atomic_json
from scripts.run_cfr69_neural_suffix import recipe,attach
from scripts.cfr69_neural_suffix_policy import SuffixPolicy,responder
from scripts.build_cfr69_p2_p1_d1_column import OwnedProbCache


def main(a):
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    a.out.mkdir(parents=True,exist_ok=True)
    policy=SuffixPolicy(a.b,a.m,prefix_mode='p1');br=responder(policy)
    rng=np.random.default_rng(712)
    direct=[np.load(a.m/n) for n in ('opening.npy','response.npy')]
    for depth in range(7):
        claims=np.sort(np.stack([rng.choice(69,depth,replace=False) for _ in range(512)]),axis=1) if depth else np.empty((512,0),int)
        hist=torch.zeros((512,69),device='cuda')
        for j in range(depth):hist[torch.arange(512,device='cuda'),torch.as_tensor(claims[:,j],device='cuda')]=1
        hand=torch.as_tensor(rng.integers(126,size=512),device='cuda')
        last=torch.as_tensor(claims[:,-1] if depth else np.full(512,-1),device='cuda')
        actual=policy.probs(hist,last,hand,depth)
        if depth==0:
            expected=torch.cat((torch.zeros((512,1),device='cuda'),torch.as_tensor(direct[0],device='cuda')[hand]),1)
        elif depth==2:
            ix=policy.prefix.pairs[torch.as_tensor(claims[:,0],device='cuda'),last]
            expected=torch.as_tensor(direct[1],device='cuda')[ix,hand]
        else:
            logits=policy.engine.model[depth%2](torch.cat((policy.engine.hand_features[hand],hist),1))
            logits[:,1:].masked_fill_(policy.engine.claim_indices[None]<=last[:,None],-torch.inf)
            expected=torch.softmax(logits,1)
        torch.testing.assert_close(actual,expected,atol=5e-6,rtol=1e-5)
        torch.testing.assert_close(actual.sum(1),torch.ones(512,device='cuda'),atol=2e-5,rtol=0)
    histories=[0,1<<1,(1<<1)|(1<<5),(1<<1)|(1<<5)|(1<<10),(1<<1)|(1<<5)|(1<<10)|(1<<20)]
    br._fetch(histories)
    for h in histories:
        np.testing.assert_allclose(br._probs(h),policy.probabilities_for_hid(h),atol=5e-6,rtol=1e-5)
    # Force eviction while fetching both frozen and neural early histories.
    small=responder(policy)
    small._probs=OwnedProbCache(small._probs.compute,4)
    churn=histories+[1<<c for c in range(12)]+[(1<<c)|(1<<20) for c in range(12)]
    for _ in range(3):
        small._fetch(churn)
        for h,row in list(small._probs.rows.items()):
            np.testing.assert_allclose(row,policy.probabilities_for_hid(h),atol=5e-6,rtol=1e-5)
    del small
    for seat in (0,1):
        expected=np.ones(126);previous=0
        for depth,claim in enumerate([1,5,10,20]):
            if depth%2!=seat:expected*=policy.probabilities_for_hid(previous)[:,claim+1]
            previous|=1<<claim
        np.testing.assert_allclose(expected,br._reach(previous,seat),atol=1e-10)
        hid=histories[2+seat]
        hands=np.arange(126)
        br.depth_one_choices_many([hid]*126,hands,seat,history_batch_size=32)
        actions,exact=br._matmul_values(hid,hands,seat,np.float64)
        got_actions,got=br._native_values(hid,hands,seat)
        assert actions==got_actions
        np.testing.assert_allclose(got,exact,atol=1e-10,rtol=1e-10)
    del br,policy;gc.collect();torch.cuda.empty_cache()
    atomic_json(a.out/'policy_checks.json',dict(status='passed',cache_eviction=True,
        prefix_probabilities=True,neural_p2_first_reply=True,reach=True,native_values=True))
    if a.policy_only:return
    config=recipe();t=make_trainer(config);engine=attach(t,a.b,a.m,prefix_mode='p1')
    t.iteration=1;tr=GPUDeepCFRPlusTraverser(t)
    # Chunked forward must agree with the original forward on the same rows.
    x=torch.randn((4096,75),device='cuda');mask=torch.ones((4096,70),device='cuda',dtype=torch.bool)
    t.traversal_inference_rows=0
    original=tr._regrets_and_strategy(0,x,mask)
    t.traversal_inference_rows=1024
    chunked=tr._regrets_and_strategy(0,x,mask)
    for got,wanted in zip(chunked,original):torch.testing.assert_close(got,wanted,atol=1e-5,rtol=1e-5)
    t.traversal_inference_rows=32768
    profiles=[]
    for seat in (0,1):
        result=tr.run_traversals(seat,4096,profile=True)
        rows=result['depth_profile'];profiles.append(rows)
        for row in rows:
            if row['depth'] in (0,2):
                assert row.get('frozen_prefix') and row['regret_records']==row['strategy_records']==0
            else: assert not row.get('frozen_prefix',False)
        first=next(row for row in rows if row['depth']==(4 if seat==0 else 1))
        assert first['regret_records']>0
        assert first['traverser_claim_edges_full']==first['traverser_claim_edges_expanded']
    for buffers in (t.regret_buffers,t.strategy_buffers):
        for seat,buf in enumerate(buffers):
            depths=buf.features[:buf.size,6:].sum(1).long()
            assert len(depths)>0 and bool((depths%2==seat).all())
            assert int(depths.min())==(4 if seat==0 else 1)
    assert [t.frozen_prefix.learned_decision_index(d) for d in (1,3,5,4,6)]==[0,1,2,0,1]
    atomic_json(a.out/'checks.json',dict(status='passed',prefix_rows=True,unrestricted_p2_rows=True,
        responder_prefetch=True,responder_reach=True,native_values=True,record_depths=True,
        first_learned_expansion=True,profiles=profiles))
    # Exercise real update/fit paths before benchmarking. Full 8M allocations
    # are retained; benchmark after three updates, not only B's short tree.
    t.iteration=0
    for buf in t.regret_buffers:buf.clear()
    for buf in t.strategy_buffers:buf.size=buf.seen=0
    for net,model in zip(t.strategy_nets,engine.model):net.load_state_dict(model.state_dict())
    updates=[]
    for _ in range(3):
        start=time.perf_counter()
        r=t.run_iteration(traversals_per_player=(4096,4096),traversal_batch_sizes=(2048,2048))
        assert all(np.isfinite(r[k]).all() for k in ('regret_loss','strategy_loss'))
        updates.append(dict(iteration=t.iteration,seconds=time.perf_counter()-start,
                            edges=r['sampled_claim_edges_by_player']))
        print(json.dumps(updates[-1]),flush=True)
    atomic_json(a.out/'updates.json',updates)
    results=[];failed=set();total=torch.cuda.get_device_properties(0).total_memory
    for batch in (512,1024,2048,4096,8192,16384,32768,65536,131072):
        for seat in (0,1):
            if seat in failed:continue
            gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            try:
                started=time.perf_counter()
                for _ in range(2):r=tr.run_traversals(seat,batch,commit_records=False)
                torch.cuda.synchronize();elapsed=(time.perf_counter()-started)/2
                row=dict(batch=batch,seat=seat,seconds=elapsed,edges=r['sampled_claim_edges'],
                         edges_per_s=r['sampled_claim_edges']/elapsed,
                         peak_bytes=torch.cuda.max_memory_allocated(),total_bytes=total)
                # Stop after measuring the high side before a certain OOM.
                if row['peak_bytes']>total*.86:failed.add(seat)
            except torch.cuda.OutOfMemoryError:
                row=dict(batch=batch,seat=seat,oom=True);failed.add(seat)
                gc.collect();torch.cuda.empty_cache()
            results.append(row);atomic_json(a.out/'sweep.json',results)
            print(json.dumps(row),flush=True)
    best=[]
    for seat in (0,1):
        valid=[r for r in results if r['seat']==seat and not r.get('oom') and r['peak_bytes']<total*.85]
        best.append(max(valid,key=lambda r:r['edges_per_s']))
    atomic_json(a.out/'recommendation.json',dict(best=best,
        traversal_seconds_for_8m=sum(4_000_000/r['edges_per_s'] for r in best)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('b','m','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--policy-only',action='store_true')
    main(p.parse_args())
