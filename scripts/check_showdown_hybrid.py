"""GPU smoke and evaluator tuning, run only after the rotation owns the GPU."""
import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from liars_poker.training.cfr_plus_69 import experiment_settings,make_trainer
from liars_poker.training.hybrid_prefix import attach_published_prefix
from liars_poker.serialization import save_policy,load_policy
from liars_poker.eval.gpu_sampled_best_response import TensorD1Evaluator,counter_uniforms
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.eval.sampled_best_response import score_trajectory
from scripts.run_cfr_plus_69_sparse_adaptive import main as launcher_main


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/neural_cfr_plus/showdown_rank6_2v3-hybrid.json'))
    p.add_argument('--name',default='2v3-hybrid');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    with patch.object(sys,'argv',['runner','--config',str(a.config),'--run-dir',str(a.output/'unused')]):
        with patch('scripts.run_cfr_plus_69_sparse_adaptive.run') as mock:launcher_main()
    cfg=experiment_settings(mock.call_args.args[0])
    # Fresh uniform tabular play generates far more suffix records than a mature
    # neural policy. Keep production capacity; a 500k smoke buffer overflowed.
    t=make_trainer(cfg)
    t.traversal_inference_rows=65536
    records=[]
    for _ in range(3):
        start=time.perf_counter()
        r=t.run_iteration(traversals_per_player=(256,256),traversal_batch_sizes=(256,256))
        assert np.isfinite(r['regret_loss']+r['strategy_loss']).all()
        records.append(dict(seconds=time.perf_counter()-start,edges=r['sampled_claim_edges_by_player']))
    for d in range(4):assert bool((t.hybrid_p2.average[d]>0).any())
    for buffers in (t.regret_buffers,t.strategy_buffers):
        for buf in buffers:assert bool((buf.features[:buf.size,6:75].sum(1)>=4).all())
    directory=a.output/'policy';save_policy(t.average_policy(),str(directory));t.hybrid_p2.export(directory)
    policy,_=load_policy(str(directory));policy.device=torch.device('cuda')
    for model in (policy.model_p1,policy.model_p2):model.to('cuda').eval()
    tensor=TensorD1Evaluator(policy,inference_rows=65536)
    reference=BatchedLimitedBestResponse(policy,cache_size=2000)
    error=0.
    for seat in (0,1):
        draws=counter_uniforms(400,0,8,71,seat)
        w=reference.hand_weights_by_player[seat]
        hands=np.searchsorted(np.cumsum(w/w.sum()),draws[:,0])
        got=tensor.play_draws(hands,draws[:,1:],seat)
        want=[score_trajectory(reference,int(h),seat,u) for h,u in zip(hands,draws[:,1:])]
        error=max(error,float(np.max(np.abs(got-want))))
    assert error<2e-6,error
    del reference,t
    torch.cuda.empty_cache()
    sweep=[]
    reference_scores=None
    for batch in (2048,8192,32768,65536):
        try:
            start=time.perf_counter();scores=tensor.sample_scores(games=65536,seed=404,trajectory_batch_size=batch)
            torch.cuda.synchronize();seconds=time.perf_counter()-start
            sweep.append(dict(trajectory_batch=batch,inference_rows=65536,seconds=seconds,
                              games_both_seats_per_s=131072/seconds))
            assert np.isfinite(scores).all()
            if reference_scores is None:reference_scores=scores.copy()
            else:np.testing.assert_allclose(scores,reference_scores,atol=2e-6,rtol=0)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache();break
    evidence=dict(correctness_max_score_error=error,sweep=sweep,updates=records)
    (a.output.parent/('evaluation_'+a.name+'.json')).write_text(json.dumps(evidence,indent=2))
    (a.output/'passed.json').write_text(json.dumps(evidence,indent=2))
    print(json.dumps(evidence),flush=True)


if __name__=='__main__':main()
