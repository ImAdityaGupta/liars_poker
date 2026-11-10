import numpy as np
import torch
from scripts.pbs30_range_eval import action_marginal, condition_action, fractional_summary, evaluate_ranges
from scripts.pbs30_runtime import Search, new_model
from scripts.pbs18_core import game18
from scripts.pbs18_value_v2 import valid_range


def test_blockers_and_call_likelihood_are_conditioned():
    joint = torch.tensor([[[.1, .3], [.6, 0.]]], dtype=torch.float64)
    pi = torch.tensor([[[.2, .8], [.8, .2]]], dtype=torch.float64)
    torch.testing.assert_close(action_marginal(joint, pi, 0), torch.tensor([[.56, .44]], dtype=torch.float64))
    post = condition_action(joint, pi[:, 0], 0)
    torch.testing.assert_close(post, torch.tensor([[[.02, .06], [.48, 0.]]], dtype=torch.float64)/.56)
    # Using the pre-CALL posterior instead would give .1 rather than .02/.56.
    assert abs(float(post[0, 0, 0])-.02/.56) < 1e-12
    assert post[0, 1, 1] == 0
    torch.testing.assert_close(action_marginal(joint.transpose(1, 2), pi, 1), action_marginal(joint, pi, 0))


def test_range_estimate_is_exact_marginal_and_reduces_variance():
    joint = torch.tensor([[[.1, .3], [.6, 0.]]], dtype=torch.float64)
    pi = torch.tensor([[[.2, .8], [.8, .2]]], dtype=torch.float64)
    terminal = torch.tensor([[1., 0.], [0., 1.]], dtype=torch.float64)
    masses = action_marginal(joint, pi, 0)[0]
    scores = torch.stack([(condition_action(joint, pi[:, a], 0)[0]*terminal).sum() for a in (0, 1)])
    mean = (masses*scores).sum()
    torch.testing.assert_close(mean, (joint[0]*terminal).sum())
    range_var = (masses*(scores-mean)**2).sum()
    conditional_var = (masses*scores*(1-scores)).sum()
    torch.testing.assert_close(range_var+conditional_var, mean*(1-mean))
    assert range_var < mean*(1-mean)


def test_fractional_ci_uses_trajectory_variance():
    summary = fractional_summary([.49, .51]*100)
    assert summary['win_percent'] == 50
    assert summary['ci95'][1]-summary['ci95'][0] < .3
    assert fractional_summary([]) is None
    assert fractional_summary([.5])['ci95'] is None


class ToySearch(Search):
    """Hand-dependent hidden iterates, also dependent on INTERNAL ranges."""
    def policies(self, last, x, y):
        tree = self.tree(last, 0)
        logits = torch.arange(tree.e*tree.h).reshape(1, tree.e, tree.h).float()
        rows = []
        for seed in (1, 2):
            raw = 1.1+torch.sin(logits*.71+seed+x[:, None, :]*3+y[:, None, :]*7)
            rows.append(tree.normalize_strategy(raw))
        return torch.stack(rows)

    def solve(self, last, actor, x, y, updates, draws=None, values=True, trace=False, **kw):
        assert updates == 2
        p = self.policies(last, x, y)
        if draws is None:
            draws = torch.full((len(x),), 2, dtype=torch.long)
        return dict(sampled_policy=p[draws-1, torch.arange(len(x))], trace=p.flatten(0, 1) if trace else None)


def exact_hand_matrix(search, defender, opponent):
    """Independent full-tree integration of both hands, all seeds and actions.

    Returns a payoff for each concrete pair; no posterior or fractional scorer.
    """
    h, k = len(search.d), search.t.shape[-1]
    root = torch.full((1, h), 1/h)
    def block(last, x, y, hid):
        tree = search.tree(last, 0)
        ps = search.policies(last, x, y)[:, 0]
        return sum((seed+1)/3*node(tree, 0, x, y, p, last, 0, hid) for seed, p in enumerate(ps))
    def node(tree, index, x, y, p, last, actor, hid):
        off, degree = int(tree.offsets[index]), int(tree.degrees[index])
        out = torch.zeros(h, h)
        for i in range(degree):
            edge, col = off+i, int(tree.column[off+i])
            if actor == defender:
                likelihood = p[edge]
            elif callable(opponent):
                likelihood = torch.as_tensor(opponent(hid) == col).float()
            else:
                likelihood = torch.full((h,), 1/degree if opponent == 'uniform' else float(i == 0))
            factor = likelihood[:, None] if actor == 0 else likelihood[None, :]
            if col == 0:
                payoff = search.t[:, :, last] if actor != defender else 1-search.t[:, :, last]
            else:
                xx = valid_range(x*p[edge]) if actor == 0 else x
                yy = valid_range(y*p[edge]) if actor == 1 else y
                child_hid = hid | (1 << (col-1))
                payoff = block(col-1, xx, yy, child_hid) if actor == 1 else node(tree, int(tree.child[edge]), xx, yy, p, col-1, 1, child_hid)
            out += factor*payoff
        return out
    return float((search.d*block(-1, root, root, 0)).sum())


def test_end_to_end_hidden_iterates_and_internal_beliefs_match_exact_game():
    torch.set_num_threads(1)
    d, t, c = game18()
    t = t[:, :, :3]
    search = ToySearch(d, t, new_model(d, t, c, width=16), graph=False)
    for opponent in ('call', 'uniform'):
        result = evaluate_ranges(search, 2, 2, 4096, 120, lambda **kw: None,
                                 opponent=opponent, batch=256, paired_terminal=True)
        for seat in (0, 1):
            expected = exact_hand_matrix(search, seat, opponent)
            stats = result['seats'][seat]
            assert abs(stats['win_percent']/100-expected) < 5*stats['standard_error']+.00001
            assert stats['integrated_terminal_variance'] > 0


def test_actual_search_and_d1_range_path_complete():
    torch.set_num_threads(1)
    d, t, c = game18()
    t = t[:, :, :4]
    result = evaluate_ranges(Search(d, t, new_model(d, t, c, width=16), graph=False),
                             4, 4, 64, 120, lambda **kw: None, batch=32)
    assert result['complete']
    assert all(s['games'] == 64 for s in result['seats'])
    assert np.isfinite(result['gap_percent'])


def test_d1_scoring_matches_exact_hidden_policy_game_without_seed_leakage():
    from scripts.pbs30_evaluation import Population, D1
    torch.set_num_threads(1)
    d, t, c = game18()
    t = t[:, :, :3]
    search = ToySearch(d, t, new_model(d, t, c, width=16), graph=False)
    seed = 847
    result = evaluate_ranges(search, 2, 4, 4096, 120, lambda **kw: None,
                             opponent='d1', batch=256, seed=seed)
    for seat in (0, 1):
        # Independent, fixed attack constructed from the same approximate
        # population, never the private iterate used by a scored trajectory.
        attack = D1(Population(search, seat, 2, 4, seed+1709+seat))
        expected = exact_hand_matrix(search, seat, lambda hid: attack.choices([hid])[0])
        stats = result['seats'][seat]
        assert abs(stats['win_percent']/100-expected) < 5*stats['standard_error']+.00001


def test_queue_switch_requires_completed_benchmark(tmp_path):
    import json
    import pytest
    from scripts.validate_pbs30_range_benchmark import main
    dest = tmp_path/'range_eval'
    dest.mkdir()
    data = dict(kind='running', results=[], selected_batch=2048)
    (dest/'summary.json').write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match='not complete'):
        main(tmp_path)
    assert not (tmp_path/'RANGE_SCORING_VALIDATED.json').exists()
    record = dict(method='range', opponent='path:reference', complete=True,
                  seats=[dict(variance=.04, win_percent=49), dict(variance=.05, win_percent=48)])
    data.update(kind='complete', results=[record]*3)
    (dest/'summary.json').write_text(json.dumps(data))
    main(tmp_path)
    assert json.loads((tmp_path/'RANGE_SCORING_VALIDATED.json').read_text())['selected_batch']==2048
