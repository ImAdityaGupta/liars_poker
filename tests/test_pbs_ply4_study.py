import torch
from scripts.pbs_ply4_study_analysis import arm_weights, public_fold


def test_matched_ply4_mass_and_common_calibration():
    ply = torch.tensor([0,4,6,8,4,4,6,4,4,4])
    fresh = torch.tensor([False]*7+[True]*3)
    train = torch.tensor([True]*5+[False]*2+[True,True,False])
    val = ~train
    base = torch.ones(10)
    nw = fresh.float()
    weights = {a: arm_weights(base, ply, fresh, nw, train, val, a)
               for a in ('historical_refit','historical_ply4_boost','fresh_ply4')}
    for w in weights.values():
        assert w[0] == 0
        assert torch.isclose(w[train].sum(), torch.tensor(1.))
        assert torch.isclose(w[val].sum(), torch.tensor(1.))
    assert torch.equal(weights['historical_refit'][val], weights['fresh_ply4'][val])
    assert torch.isclose(weights['historical_ply4_boost'][train & (ply==4)].sum(), weights['fresh_ply4'][train & (ply==4)].sum())
    assert weights['historical_refit'][train & fresh].sum() == 0


def test_whole_history_fold_is_identical_across_beliefs_and_sources():
    lo = torch.tensor([19,19,19,21,21,1])
    hi = torch.tensor([0,0,0,1,1,0])
    got = public_fold(lo,hi)
    assert got[0] == got[1] == got[2]
    assert got[3] == got[4]
    assert bool(((got >= 0) & (got < 8)).all())
