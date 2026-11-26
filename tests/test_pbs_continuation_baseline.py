import torch
from scripts.pbs_continuation_baseline import backup_policy_row, posterior_values, BaselineValue
from scripts.pbs55_runtime import game55
from scripts.pbs_fixed_seat import SeatValue


def test_fixed_policy_backup_matches_explicit_tree_and_conditional_values():
    torch.manual_seed(37)
    h, k = 3, 4
    d = torch.rand(h, h, dtype=torch.float64)
    d[0, 2] = 0
    d /= d.sum()
    truth = (torch.rand(h, h, k) > .5).double()
    policy = torch.zeros(k+1, h, k+1, dtype=d.dtype)
    for last in range(-1, k):
        legal = ([0] if last >= 0 else []) + list(range(last+2, k+1))
        p = torch.rand(h, len(legal), dtype=d.dtype)
        policy[last+1, :, legal] = p/p.sum(1, keepdim=True)
    payoff = torch.zeros(2, k+1, h, h, dtype=d.dtype)
    for last in range(k-1, -2, -1):
        backup_policy_row(d, truth, policy, payoff, last)
    def walk(last, actor, i, j):
        p = policy[last+1, i if actor == 0 else j]
        value = float(p[0]*(1-2*truth[i, j, last])*(1-2*actor)) if last >= 0 else 0.
        for claim in range(last+1, k):
            value += float(p[claim+1])*walk(claim, 1-actor, i, j)
        return value
    for last in range(-1, k):
        for actor in (0, 1):
            for i in range(h):
                for j in range(h):
                    assert abs(float(payoff[actor, last+1, i, j])-float(d[i,j])*walk(last,actor,i,j)) < 1e-12
    x = torch.tensor([[1., 2., 0.], [0., 1., 0.]], dtype=d.dtype)
    y = torch.tensor([[0., 0., 1.], [2., 3., 1.]], dtype=d.dtype)
    last = torch.tensor([1, 2]); actor = torch.tensor([0, 1])
    a, b = posterior_values(payoff, d, last, x, y, actor)
    for n in range(2):
        joint = d*x[n, :, None]*y[n, None, :]
        m0, m1 = joint.sum(1)/joint.sum(), joint.sum(0)/joint.sum()
        assert abs(float(a[n]@m0+b[n]@m1)) < 1e-12
        assert max(float(a[n].abs().max()), float(b[n].abs().max())) <= 1+1e-12
        for i in range(h):
            mass = d[i]*y[n]
            if mass.sum() > 0:
                expected = sum(float(mass[j])*walk(int(last[n]),int(actor[n]),i,j) for j in range(h))/float(mass.sum())
                assert abs(float(a[n,i])-expected) < 1e-12


def test_added_features_preserve_warm_predictions_and_change_with_ranges():
    torch.manual_seed(11)
    d, t, c = game55('cpu')
    old = SeatValue(d, t, c)
    with torch.no_grad():
        old.trunk[-1].weight.normal_(0, .02)
    payoff = torch.zeros(2, 70, len(c), len(c))
    payoff[0] = .25*d; payoff[1] = -.25*d
    model = BaselineValue(d, t, c, 'augment', payoff)
    model.import_trunk(old.state_dict())
    x = torch.rand(3, len(c)); y = torch.rand_like(x)
    last = torch.tensor([0, 24, 62]); actor = torch.tensor([0, 1, 0])
    with torch.no_grad():
        a, b = old.nonterminal(last, x, y, actor), model.nonterminal(last, x, y, actor)
    assert max(float((u-v).abs().max()) for u,v in zip(a,b)) < 1e-6
