"""Real 69-claim hybrid correctness and GPU throughput checks (run on VM)."""
import argparse,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.run_cfr69_neural_suffix import recipe,attach
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from liars_poker.training.cfr_plus_69 import make_trainer
from liars_poker.training.hybrid_p2 import HybridP2,load_p2_tables
from liars_poker.training.average_policy_refit import atomic_json
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from scripts.cfr69_neural_suffix_policy import SuffixPolicy,responder
from scripts.build_cfr69_p2_p1_d1_column import OwnedProbCache

B=Path('artifacts/cfr69_opening_rollout_bench_20261020/base_policy')
M=Path('artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000')
R=Path('artifacts/cfr69_r_meta_20261024/solve_r06/snapshot_02000')


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    trainer=make_trainer(recipe());engine=attach(trainer,B,M,prefix_mode='p1')
    pairs,weights=deal_distribution(trainer.spec,engine.hands)
    h=trainer.hybrid_p2=HybridP2(M,R,engine.hand_features,pairs,weights)
    for net,model in zip(trainer.strategy_nets,engine.model):net.load_state_dict(model.state_dict())
    rng=np.random.default_rng(729)
    def features(claims,hands):
        hist=torch.zeros((len(hands),69),device='cuda')
        hist.scatter_(1,torch.as_tensor(claims,device='cuda'),1)
        return torch.cat((engine.hand_features[torch.as_tensor(hands,device='cuda')],hist),1)
    for depth in (1,3):
        claims=np.sort(np.stack([rng.choice(69,depth,replace=False) for _ in range(2048)]),axis=1)
        x=features(claims,rng.integers(126,size=len(claims)))
        mask=(torch.arange(70,device='cuda')[None]>torch.as_tensor(claims[:,-1],device='cuda')[:,None]+1)
        mask[:,0]=True
        _,p=h.values_strategy(x,depth,mask)
        torch.testing.assert_close(p,h.prefix.probs(x,depth),atol=2e-7,rtol=2e-5)
        torch.testing.assert_close(p.sum(1),torch.ones(len(x),device='cuda'),atol=2e-6,rtol=0)
    joint=np.zeros((126,126));joint[pairs[:,0],pairs[:,1]]=weights
    opening,response=[v.cpu().numpy() for v in h.prefix.tables[:2]]
    for c,r,a,y in [(0,1,2,0),(1,15,44,17),(2,60,68,125)]:
        pi=int(h.prefix.pairs[c,r]);ti=int(h.prefix.triples[c,r,a])
        expected=np.sum(joint[:,y]*opening[:,c]*response[pi,:,a+1])
        np.testing.assert_allclose(float(h.counterfactual_mass[1][ti,y]),expected,atol=1e-12,rtol=1e-5)
    # Same infoset, opposing increments: clip once after the entire iteration.
    x=features(np.array([[0],[0]]),np.array([0,0]));adv=torch.zeros((2,70),device='cuda')
    adv[:,0]=torch.tensor([-2.,1.],device='cuda')
    old=h.regrets[0][0,0].clone();h.regrets[0][0,0]=0;h.regrets[0][0,0,0]=.5
    h.begin_iteration((2,2));h.add_regrets(x,1,adv,torch.ones(2,device='cuda'))
    assert float(h.regrets[0][0,0,0])==.5
    h.finish_player(1);assert float(h.regrets[0][0,0,0])==0
    h.regrets[0][0,0]=old
    # Average own reach 0.9 then 0.1; iteration weights 1 then 2 -> 9:2.
    for k,visits,action,iw in [(10,9,0,1),(100,10,2,2)]:
        xx=x[:1].expand(visits,-1);p=torch.zeros((visits,70),device='cuda');p[:,action]=1
        h.begin_iteration((k,k));h.add_average(xx,1,p,torch.full((visits,),float(iw),device='cuda'))
    row=h.average[0][0,0];torch.testing.assert_close(row[[0,2]],torch.tensor([.9,.2],device='cuda'))
    h.average[0].zero_();h.row_seen[0].zero_()
    # Three actual updates. No early P2 row may leak into neural training.
    updates=[]
    for _ in range(3):
        start=time.perf_counter()
        r=trainer.run_iteration(traversals_per_player=(8192,4096),traversal_batch_sizes=(4096,2048))
        assert all(np.isfinite(r[k]).all() for k in ('regret_loss','strategy_loss'))
        for buffers in (trainer.regret_buffers,trainer.strategy_buffers):
            for seat,buf in enumerate(buffers):
                depths=buf.features[:buf.size,6:75].sum(1)
                assert len(depths)>0 and bool((depths>=(4 if seat==0 else 5)).all())
        assert min(h.metrics['regret_records'])>0 and min(h.metrics['average_records'])>0
        updates.append(dict(iteration=trainer.iteration,seconds=time.perf_counter()-start,
                            edges=r['sampled_claim_edges_by_player'],tables=h.metrics))
        print(json.dumps(updates[-1]),flush=True)
    # State round-trip, lossless publication and correct responder ranges.
    state=h.state_dict();saved=h.regrets[0].clone();h.regrets[0].zero_();h.load_state_dict(state)
    assert torch.equal(saved,h.regrets[0]);del state,saved
    h.export(out/'published')
    loaded=load_p2_tables(out/'published'/'p2_tables.pt.zst')
    for wanted,actual in zip(h.average_tables(),loaded):assert torch.equal(wanted.cpu(),actual)
    policy=SuffixPolicy(B,M,out/'published');br=responder(policy)
    histories=[0,1,3,7,15,31]+[1<<c for c in range(12)]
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
    del br,policy,loaded;gc.collect();torch.cuda.empty_cache()
    atomic_json(out/'checks.json',dict(status='passed',reach=True,aggregate_before_clip=True,
        root_normalised_reach_average=True,record_routing=True,checkpoint_state=True,
        lossless_publication=True,responder_cache_and_range=True,updates=updates))
    # Real trained-state batches, sweep up until the memory guard or OOM.
    tr=trainer._gpu_traverser;results=[];done=set()
    for batch in (2048,4096,8192,32768,65536,131072,262144):
        for seat in (0,1):
            if seat in done:continue
            try:
                torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                r=tr.run_traversals(seat,batch,commit_records=False)
                torch.cuda.synchronize();seconds=time.perf_counter()-start
                peak=torch.cuda.max_memory_allocated()
                record=dict(seat=seat,batch=batch,seconds=seconds,peak_gib=peak/1024**3,
                            edges_per_second=r['sampled_claim_edges']/seconds)
                results.append(record);print(json.dumps(record),flush=True)
                if peak>torch.cuda.get_device_properties(0).total_memory*.7:done.add(seat)
            except torch.cuda.OutOfMemoryError:
                done.add(seat);results.append(dict(seat=seat,batch=batch,oom=True))
                gc.collect();torch.cuda.empty_cache()
    atomic_json(out/'throughput.json',results)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('artifacts/cfr69_hybrid_p2_checks_20261026'))
    main(ap.parse_args().out)
