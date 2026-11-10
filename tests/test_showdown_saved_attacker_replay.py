import numpy as np
import pytest
import torch
from liars_poker.core import GameSpec
from liars_poker.policies.neural import NeuralPolicy
from scripts import run_showdown_four_meta as runner


@pytest.mark.parametrize('target',[0,1])
def test_saved_attacker_keeps_original_d1_reference(tmp_path,monkeypatch,target):
    torch.set_num_threads(1);torch.manual_seed(37)
    spec=GameSpec(3,4,1,('RankHigh','Pair'),True,False,2)
    policies={name:NeuralPolicy(spec,hidden_sizes=(8,)) for name in ('new','early','old')}
    monkeypatch.setattr(runner,'load',lambda path:policies[str(path)])
    real=runner.D1Oracle;references=[]
    def oracle(policy,seat):
        references.append(policy)
        return real(policy,seat)
    monkeypatch.setattr(runner,'D1Oracle',oracle)
    config=dict(eval_games=64,seed=81)
    assert runner.optimized_replay(tmp_path,'cross','new','early',target,config,float('inf'),oracle_policy_path='old')
    assert references==[policies['old']]
    result=runner.read_json(tmp_path/'evaluations/cross/summary.json')
    assert result['policy']=='new' and result['oracle_policy']=='old'
    assert 0<=result['win_rate']<=1 and result['games']==64
    # Explicitly fixing the oracle to the current target reproduces legacy own-D1 replay.
    assert runner.optimized_replay(tmp_path,'legacy','new','early',target,config,float('inf'))
    assert runner.optimized_replay(tmp_path,'same','new','early',target,config,float('inf'),oracle_policy_path='new')
    np.testing.assert_array_equal(np.load(tmp_path/'evaluations/legacy/scores_000000000.npy'),
                                  np.load(tmp_path/'evaluations/same/scores_000000000.npy'))
