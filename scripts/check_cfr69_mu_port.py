"""Independent P2 range/score and three-claim rollout checks for the mu port."""
from itertools import combinations
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_cfr69_p2_four_claim import setup,rollout
from scripts.benchmark_cfr69_first_response_leaves import run_prefix
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout
from scripts.run_cfr69_guarded_first_response import OverlayResponder
from scripts.build_cfr69_p2_p1_d1_column import VectorizedFirstReplyBR
from liars_poker.serialization import load_policy


def main():
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    root=Path('artifacts/cfr69_machine_benchmark');root.mkdir(parents=True,exist_ok=True)
    snapshot='artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i'
    suffix=snapshot+'/average_policy'
    args=SimpleNamespace(defender_seat=0,opponent='d1',blueprint=suffix,snapshot=snapshot,fetch_batch=512,responder_batch=32)
    engine,br=setup(args);policy=br.opponent
    base,_=load_policy(suffix);base.device=torch.device('cuda');base.model_p1.to('cuda');base.model_p2.to('cuda')
    opening=policy.prefix.tables[0].cpu().numpy();response=policy.prefix.tables[1].cpu().numpy()
    rows={sum(1<<int(c) for c in h):response[i] for i,h in enumerate(combinations(range(69),2))}
    reference=OverlayResponder(base,opening,rows,cache_size=32000)
    ref_engine=BatchedOpeningRollout(suffix,'cuda');ref_engine.responder=reference
    ref_engine.batch_responder=True;ref_engine.responder_history_batch_size=32
    rng=np.random.default_rng(202610264);reach_error=score_error=0.;choices=0
    roots=[(0,1,2),(0,12,28),(6,24,39),(12,35,61),(64,66,68)]
    for hist in roots+[(0,3,6,14,25),(5,10,20,30,40,50,60)]:
        hid=sum(1<<c for c in hist);hands=np.arange(126)
        a=br._reach(hid,1);b=reference._reach(hid,1)
        reach_error=max(reach_error,float(abs(a-b).max()));np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-6)
        actions,values=br._native_values(hid,hands,1)
        ra,rv=VectorizedFirstReplyBR._matmul_values(reference,hid,hands,1,np.float64)
        assert actions==ra
        score_error=max(score_error,float(abs(values-rv).max()))
        np.testing.assert_allclose(values,rv,atol=1e-7,rtol=2e-5)
        chosen=br.depth_one_choices_many([hid]*126,hands,1)
        chosen_col=np.array([actions.index(int(c)) for c in chosen])
        loss=rv.max(1)-rv[np.arange(126),chosen_col]
        assert loss.max()<1e-6
        choices+=len(chosen)
    pairs=np.load('artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16/hand_pairs.npy')
    pairs=pairs[rng.choice(len(pairs),1024,replace=False)]
    h0=np.repeat(pairs[:,0],4).astype(np.uint8);h1=np.repeat(pairs[:,1],4).astype(np.uint8)
    errors=[]
    for hist in roots:
        draws=rng.random((len(h0),69),dtype=np.float32);hid=sum(1<<c for c in hist)
        first=br.depth_one_choices_many([hid]*126,np.arange(126),1)
        actual=rollout(engine,hist,h0,h1,draws,first_choices=first,cached=True)
        expected=run_prefix(ref_engine,h0,h1,hist[0],hist[1],np.full(len(h0),hist[2],np.uint8),draws)
        delta=np.abs(actual-expected);errors.append(dict(root=hist,max=float(delta.max()),mean=float(delta.mean())))
        assert delta.mean()<2e-5 and delta.max()<2e-3,errors[-1]
        if hist[-1]==68:
            truth=engine.truth[68].cpu().numpy()[h0,h1]
            np.testing.assert_array_equal(actual,np.where(truth,1.,-1.))
    result=dict(passed=True,reach_error=reach_error,score_error=score_error,choices_checked=choices,rollouts=errors)
    # Mu's boundary is before P2's second action: a fixed full S opponent must
    # still use its second-action table here, not silently switch to its network.
    fixed_errors=[]
    for label,path,opponent_snapshot in [
        ('B','artifacts/cfr69_opening_rollout_bench_20261020/base_policy',None),
        ('J','artifacts/cfr69_opening_rollout_bench_20261020/j_policy',None),
        ('S',suffix,'artifacts/cfr69_rho_meta_20261026/seed_s')]:
        a=SimpleNamespace(defender_seat=0,opponent='b',blueprint=suffix,
                          opponent_policy=path,opponent_snapshot=opponent_snapshot)
        eng,_=setup(a);ref=BatchedOpeningRollout(suffix,'cuda',opponent=path)
        for hist in (roots[0],roots[3]):
            rows=(eng.fixed_first_policy.second_row(sum(1<<c for c in hist))
                  if opponent_snapshot else None)
            draws=rng.random((len(h0),69),dtype=np.float32)
            actual=rollout(eng,hist,h0,h1,draws,first_probs=rows,dedup=True)
            expected=run_prefix(ref,h0,h1,hist[0],hist[1],np.full(len(h0),hist[2],np.uint8),draws,
                                first_p2_rows=torch.as_tensor(rows,device='cuda') if rows is not None else None)
            error=np.abs(actual-expected)
            assert error.mean()<2e-5 and error.max()<2e-3,(label,hist,error.max())
            fixed_errors.append(dict(opponent=label,root=hist,mean=float(error.mean()),max=float(error.max())))
        del eng,ref
    result['fixed_rollouts']=fixed_errors
    (root/'mu_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
