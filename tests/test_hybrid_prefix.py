from itertools import combinations, combinations_with_replacement
import json
import sys
from unittest.mock import patch
import numpy as np
import torch
from liars_poker.core import GameSpec
from liars_poker.training.hybrid_prefix import HybridPrefix, PrefixLayout, attach_published_prefix
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.serialization import save_policy, load_policy
from liars_poker.eval.gpu_sampled_best_response import TensorD1Evaluator, counter_uniforms
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.eval.sampled_best_response import score_trajectory


def spec():return GameSpec(3,4,1,('RankHigh','Pair','Trips'),True,False,2)


def features(s,depth):
    k=9;rows=[]
    for hist in combinations(range(k),depth):
        for hand in combinations_with_replacement(range(s.ranks),s.hand_size_for(depth%2)):
            rows.append([hand.count(r) for r in range(s.ranks)]+[int(c in hist) for c in range(k)])
    return torch.tensor(rows,dtype=torch.float32)


def test_packed_indices_cover_every_legal_entry_once():
    for depth in range(4):
        layout=PrefixLayout(spec(),depth,'cpu');x=features(spec(),depth)
        indices,legal=layout.indices(x)
        # Independent enumeration checks uniqueness and exact packed bounds.
        assert torch.equal(indices[legal].sort().values,torch.arange(layout.entries))
        _,p=layout.probs(torch.zeros(layout.entries),x)
        torch.testing.assert_close(p.sum(1),torch.ones(len(x)))
        assert (p[~legal]==0).all()


def test_aggregate_before_clip_and_opposing_root_average():
    h=HybridPrefix(spec(),'cpu');x=features(spec(),0)[:1].repeat(2,1)
    indices,legal=h.layouts[0].indices(x);col=1;idx=indices[0,col]
    h.regrets[0][idx]=.5
    h.begin_iteration((2,10));delta=torch.zeros((2,10));delta[:,col]=torch.tensor([-2.,1.])
    h.add_regrets(x,0,delta,torch.ones(2));assert h.regrets[0][idx]==.5
    h.finish_player(0);assert h.regrets[0][idx]==0
    p=torch.zeros((2,10));p[:,col]=1
    h.add_average(x,0,p,torch.tensor([1.,2.]));torch.testing.assert_close(h.average[0][idx],torch.tensor(.3))


def test_serialized_hybrid_tensor_and_reference_match(tmp_path):
    torch.set_num_threads(1);torch.manual_seed(42)
    s=spec();h=HybridPrefix(s,'cpu');p=NeuralPolicy(s,hidden_sizes=(8,))
    for avg in h.average:avg.uniform_(.01,1)
    save_policy(p,str(tmp_path));h.export(tmp_path)
    p,_=load_policy(str(tmp_path));tensor=TensorD1Evaluator(p,inference_rows=37,parent_chunk=3)
    ref=BatchedLimitedBestResponse(p)
    for d in range(4):
        x=features(s,d);_,want=h.layouts[d].probs(h.average[d],x)
        got=p._model(d%2)(x).softmax(1)
        torch.testing.assert_close(got,want)
    for seat in (0,1):
        draws=counter_uniforms(22,0,30,ref.k+2,seat)
        weights=ref.hand_weights_by_player[seat]
        hands=np.searchsorted(np.cumsum(weights/weights.sum()),draws[:,0])
        got=tensor.play_draws(hands,draws[:,1:],seat)
        want=[score_trajectory(ref,int(hh),seat,u) for hh,u in zip(hands,draws[:,1:])]
        np.testing.assert_allclose(got,want,atol=1e-6)


def test_training_checkpoint_and_publication_resume(tmp_path):
    from scripts.run_cfr_plus_69_sparse_adaptive import main, load_run, save_checkpoint, save_snapshot
    from liars_poker.training.cfr_plus_69 import experiment_settings
    s=spec();cfg=dict(recipe='d8m',spec=s.to_dict(),device='cpu',root_weights=[1,1],
        hybrid_prefix_moves=4,regret_hidden_sizes=[8],strategy_hidden_sizes=[8],q_hidden_size=8,
        regret_train_steps=1,strategy_train_steps=1,regret_batch_size=16,
        regret_buffer_capacity=10000,strategy_buffer_capacity=10000,traversal_batch_size=16,
        edge_target=1000,k_start=32,k_end=32,o4_steps=2,o4_batch=16,snapshot_iterations=2)
    path=tmp_path/'config.json';path.write_text(json.dumps(cfg));run=tmp_path/'run';run.mkdir()
    with patch.object(sys,'argv',['runner','--config',str(path),'--run-dir',str(run)]):
        with patch('scripts.run_cfr_plus_69_sparse_adaptive.run') as mock:main()
    config=experiment_settings(mock.call_args.args[0])
    t,progress,replay,fitter,controller=load_run(run,config)
    for _ in range(2):
        result=t.run_iteration(traversals_per_player=(64,64),traversal_batch_sizes=(16,16))
        assert np.isfinite(result['regret_loss']).all()
    for d in range(4):assert h_nonzero(t.hybrid_p2.average[d])
    for buffers in (t.regret_buffers,t.strategy_buffers):
        for buf in buffers:
            assert (buf.features[:buf.size,s.ranks:].sum(1)>=4).all()
    progress['iteration']=t.iteration;progress['pending_snapshot']='00000002i'
    save_checkpoint(t,run,progress,replay,fitter,controller)
    restored,*_=load_run(run,config)
    for a,b in zip(t.hybrid_p2.regrets,restored.hybrid_p2.regrets):assert torch.equal(a,b)
    save_snapshot(t,run,progress,config)
    p,_=load_policy(str(run/'snapshots/00000002i/average_policy'))
    x=features(s,0);_,want=t.hybrid_p2.layouts[0].probs(t.hybrid_p2.average[0],x)
    torch.testing.assert_close(p._model(0)(x).softmax(1),want)


def h_nonzero(x):return bool((x>0).any())
