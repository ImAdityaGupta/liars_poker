"""Real-game both-seat table, reach, serialization, traversal and GPU checks."""
import argparse,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.run_cfr69_neural_suffix import recipe,attach
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from liars_poker.training.cfr_plus_69 import make_trainer
from liars_poker.training.hybrid_both import HybridBoth,NoFrozenDecisions
from liars_poker.training.average_policy_refit import atomic_json
from scripts.cfr69_neural_suffix_policy import SuffixPolicy,responder
from scripts.build_cfr69_p2_p1_d1_column import OwnedProbCache

B=Path('artifacts/cfr69_opening_rollout_bench_20261020/base_policy')
M=Path('artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000')
R=Path('artifacts/cfr69_r_meta_20261024/solve_r06/snapshot_02000')

def main(out):
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    trainer=make_trainer(recipe());engine=attach(trainer,B,M,R)
    trainer.traversal_inference_rows=32768
    pairs,w=deal_distribution(trainer.spec,engine.hands)
    h=trainer.hybrid_p2=HybridBoth(M,R,engine.hand_features,pairs,w)
    trainer.frozen_prefix=NoFrozenDecisions(h.prefix)
    assert not any(trainer.frozen_prefix.is_fixed(d) for d in range(70))
    for net,model in zip(trainer.strategy_nets,engine.model):net.load_state_dict(model.state_dict())
    rng=np.random.default_rng(1099)
    def features(claims,hands):
        hist=torch.zeros((len(hands),69),device='cuda')
        if np.shape(claims)[1]:hist.scatter_(1,torch.as_tensor(claims,device='cuda'),1)
        return torch.cat((engine.hand_features[torch.as_tensor(hands,device='cuda')],hist),1)
    for depth in range(4):
        claims=np.sort(np.stack([rng.choice(69,depth,replace=False) for _ in range(2048)]),axis=1)
        x=features(claims,rng.integers(126,size=len(claims)))
        mask=torch.ones((len(x),70),device='cuda',dtype=torch.bool)
        if depth:mask[:,1:]=torch.arange(69,device='cuda')[None]>torch.as_tensor(claims[:,-1],device='cuda')[:,None]
        else:mask[:,0]=False
        _,p=h.values_strategy(x,depth,mask)
        torch.testing.assert_close(p,h.prefix.probs(x,depth),atol=3e-7,rtol=2e-5)
        assert (p[~mask]==0).all()
    joint=np.zeros((126,126));joint[pairs[:,0],pairs[:,1]]=w
    p2first=h.prefix.tables[2].cpu().numpy()
    for c,r,x in [(0,1,0),(1,25,17),(7,68,125)]:
        pi=int(h.prefix.pairs[c,r]);expected=joint[x]@p2first[c,:,r+1]
        np.testing.assert_allclose(float(h.p1.counterfactual_mass[1][pi,x]),expected,rtol=2e-5,atol=1e-12)
    # P1 counterfactual prior deliberately excludes its own opening probability.
    np.testing.assert_allclose(h.p1.counterfactual_mass[0].cpu().numpy(),joint.sum(1),rtol=2e-6)
    # Aggregate opposing increments before clipping, normalized by own traversals.
    for seat,depth,claims in [(h.p1,0,[[],[]]),(h.p2,1,[[0],[0]])]:
        x=features(np.array(claims,dtype=np.int64),np.array([0,0]));key,_=seat.keys(x,depth)
        rows=seat.regrets[0].reshape(-1,70);row=int(key[0]);old=rows[row].clone();action=2
        rows[row].zero_();rows[row,action]=.5
        advantage=torch.zeros((2,70),device='cuda');advantage[:,action]=torch.tensor([-2.,1.],device='cuda')
        seat.begin_iteration((2,2));seat.add_regrets(x,depth,advantage,torch.ones(2,device='cuda'))
        assert float(rows[row,action])==.5
        seat.finish_player(depth%2);assert float(rows[row,action])==0;rows[row]=old
        # Different numbers of opposing traversals must not change iteration weights.
        for roots,visits,action,iw in [(10,9,2,1),(100,10,3,2)]:
            xx=x[:1].expand(visits,-1);p=torch.zeros((visits,70),device='cuda');p[:,action]=1
            seat.begin_iteration((roots,roots));seat.add_average(xx,depth,p,torch.full((visits,),float(iw),device='cuda'))
        torch.testing.assert_close(seat.average[0].reshape(-1,70)[row,[2,3]],torch.tensor([.9,.2],device='cuda'))
        seat.average[0].zero_();seat.row_seen[0].zero_()
    updates=[]
    for _ in range(3):
        t=time.perf_counter();v=trainer.run_iteration(traversals_per_player=(1024,1024),traversal_batch_sizes=(128,128))
        assert all(np.isfinite(v[k]).all() for k in ('regret_loss','strategy_loss'))
        for buffers in (trainer.regret_buffers,trainer.strategy_buffers):
            for seat,buf in enumerate(buffers):
                depths=buf.features[:buf.size,6:75].sum(1)
                assert len(depths)>0 and (depths>=(4 if seat==0 else 5)).all()
        for seat in (h.p1,h.p2):
            assert min(seat.metrics['regret_records'])>0 and min(seat.metrics['average_records'])>0
        updates.append(dict(iteration=trainer.iteration,seconds=time.perf_counter()-t,edges=v['sampled_claim_edges_by_player'],tables=h.metrics))
        print(json.dumps(updates[-1]),flush=True)
    state=h.state_dict();saved=h.p1.regrets[0].clone();h.p1.regrets[0].zero_();h.load_state_dict(state)
    assert torch.equal(saved,h.p1.regrets[0]);del state,saved
    publication=out/'published';publication.mkdir(exist_ok=True);h.export(publication)
    policy=SuffixPolicy(B,publication,publication)
    for expected,actual in zip(h.p1.average_tables()+h.p2.average_tables(),policy.prefix.tables):
        assert torch.equal(expected,actual)
    br=responder(policy);histories=[0,1,3,7,15,31]+[1<<c for c in range(20)]
    br._probs=OwnedProbCache(br._probs.compute,4)
    for _ in range(2):
        br._fetch(histories)
        for hid,row in list(br._probs.rows.items()):np.testing.assert_allclose(row,policy.probabilities_for_hid(hid),atol=2e-6)
    for seat in (0,1):
        expected=np.ones(126);hid=0
        for depth,c in enumerate([0,1,2,3,4]):
            if depth%2!=seat:expected*=policy.probabilities_for_hid(hid)[:,c+1]
            hid|=1<<c
        np.testing.assert_allclose(br._reach(hid,seat),expected,atol=1e-10)
    del br,policy;gc.collect();torch.cuda.empty_cache()
    atomic_json(out/'checks.json',dict(status='passed',no_frozen_decisions=True,seed_policy_equivalence=True,
        counterfactual_prior=True,aggregate_before_clip=True,root_normalized_average=True,record_routing=True,
        table_roundtrip=True,lossless_publication=True,responder_ranges=True,updates=updates))
    # Sweep both seats upward on the trained state; cap at 75% VRAM to reserve later fitting space.
    timings=[];done=set();tr=trainer._gpu_traverser
    for batch in (128,256,512,1024,2048,4096,8192,16384,32768,65536,131072):
        for seat in (0,1):
            if seat in done:continue
            try:
                torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
                result=tr.run_traversals(seat,batch,commit_records=False);torch.cuda.synchronize()
                elapsed=time.perf_counter()-t;peak=torch.cuda.max_memory_allocated()
                timings.append(dict(seat=seat,batch=batch,seconds=elapsed,peak_gib=peak/1024**3,edges_per_second=result['sampled_claim_edges']/elapsed))
                if peak>.75*torch.cuda.get_device_properties(0).total_memory:done.add(seat)
            except torch.cuda.OutOfMemoryError:
                timings.append(dict(seat=seat,batch=batch,oom=True));done.add(seat);gc.collect();torch.cuda.empty_cache()
            print(json.dumps(timings[-1]),flush=True)
    atomic_json(out/'throughput.json',timings)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
