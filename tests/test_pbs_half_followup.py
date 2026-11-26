import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_half_followup import make_model, coverage
from scripts.pbs_representation import compact_state
from scripts.pbs18_value_v2 import valid_range


def test_zero_shortcut_keeps_bounded_composition_identical():
    torch.set_num_threads(1)
    d, t, c = game55('cpu')
    torch.manual_seed(810)
    reference = HalfCallValue(d, t, c, width=16).eval()
    # A real zero output layer, as used at the start of the learner.
    torch.nn.init.zeros_(reference.trunk[-1].weight)
    torch.nn.init.zeros_(reference.trunk[-1].bias)
    saved = dict(model=compact_state(reference), model_config=reference.config())
    shortcut = make_model(d, t, c, saved, zero=True)
    x = valid_range(torch.rand(8, len(c)))
    y = valid_range(torch.rand(8, len(c)))
    x[0, 1:] = 0; y[1, 2:] = 0  # Include concentrated beliefs.
    lasts = torch.tensor([0, 3, 15, 27, 49, 57, 65, 68])
    actors = torch.arange(8) % 2
    with torch.no_grad():
        a = reference(lasts, x, y, actors)
        b = shortcut(lasts, x, y, actors)
        for aa, bb in zip(a, b):
            assert torch.equal(aa, bb)


def test_coverage_counts_distinct_histories_not_repeated_captures():
    data = dict(stratum=torch.zeros(4,dtype=torch.long), last=torch.tensor([3,3,4,4]),
        actor=torch.zeros(4,dtype=torch.long), history_lo=torch.tensor([15,15,23,27]),
        history_hi=torch.zeros(4,dtype=torch.long), query_ply=torch.full((4,),4),
        query_kind=torch.tensor([0,1,0,1]))
    got=coverage(data)['strata'][0]
    assert got['rows']==4 and got['histories']==3 and got['keys']==2
    assert got['largest_key_share']==.5
