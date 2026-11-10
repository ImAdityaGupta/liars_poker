import numpy as np
import pytest
import torch
from scripts.pbs18_core import game18
from scripts.pbs30_runtime import Search, new_model
from scripts.pbs30_response_service import MeanSearch, IntegratedPopulation, IntegratedD1, QueryStore, opening_proposal


def small_game():
    torch.set_num_threads(1)
    torch.manual_seed(331)
    d, t, c = game18()
    t = t[:, :, :5]
    net = new_model(d, t, c, width=16)
    torch.nn.init.normal_(net.trunk[-1].weight, std=.03)
    return Search(d, t, net, graph=False)


def test_exact_mean_matches_all_actual_iterates_including_zero_support():
    search = small_game()
    x = torch.rand(4, 10)
    x[:, :4] = 0
    x /= x.sum(1, keepdim=True)
    y = x.flip(1)
    reference = search.solve(0, 0, x, y, 16, trace=True, values=False)['trace'].reshape(16, 4, -1, 10)
    weights = torch.arange(1, 17).float()/136
    expected = (reference*weights[:, None, None, None]).sum(0)
    mean = MeanSearch(search)
    for seat in (0, 1):
        got = mean.solve(0, x, y, 16, seat)
        torch.testing.assert_close(got, expected[:, mean.edges(0, seat)], atol=2e-7, rtol=1e-6)
    # Dedup preserves input multiplicity and order; no trace reconstruction.
    got = mean.solve(0, x[[1, 1, 3, 0]], y[[1, 1, 3, 0]], 16, 0)
    torch.testing.assert_close(got, expected[[1, 1, 3, 0]][:, mean.edges(0, 0)], atol=2e-7, rtol=1e-6)


def test_segmented_tree_matches_counterfactual_backup():
    from scripts.pbs30_segment_tree import SegmentTree
    search = small_game()
    ordinary = search.tree(0, 0)
    segment = SegmentTree(search.d, search.t, 0, 0, depth=2)
    x = torch.rand(3, 10)
    y = torch.rand_like(x)
    p = ordinary.normalize_strategy(torch.rand(3, ordinary.e, 10))
    with torch.no_grad():
        reach = ordinary.reaches(p, x, y)
        reference = ordinary.backup(p, reach, model=search.net)
        got = segment.backup(p, reach, model=search.net)
        for a, b in zip(reference[0]+reference[1], got[0]+got[1]):
            torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(ordinary.normalize_strategy(p), segment.normalize_strategy(p), atol=1e-7, rtol=1e-6)


def test_canonical_batch_is_shared_by_play_and_query_engines():
    search = small_game()
    search.canonical_batch = 8
    x = torch.rand(3, 10)
    x /= x.sum(1, keepdim=True)
    y = x.flip(1)
    result = search.solve(0, 0, x, y, 8, trace=True, values=False)
    mean = MeanSearch(search)
    got = mean.solve(0, x, y, 8, 0)
    expected = (result['trace'].reshape(8, 3, -1, 10)*torch.arange(1, 9)[:, None, None, None]/36).sum(0)
    torch.testing.assert_close(got, expected[:, mean.edges(0, 0)], atol=2e-7, rtol=1e-6)
    assert all(key[2] == 8 for key in mean.engines)
    assert all(key[2] == 8 for key in search.engines)


def test_conditional_importance_formula_enumerates_exactly():
    deal = np.array([[.0, .2, .1], [.2, .1, .4]])
    likelihood = np.array([[0., 0., .01], [.2, 0., .6], [.8, .9, 1.]])
    weights = np.array([1., 2., 3.])/6
    q, reach, z = opening_proposal(deal, likelihood, weights)
    v = np.random.default_rng(431).random((3, 2, 3))
    direct = np.einsum('xy,ty,t,txy->x', deal, likelihood, weights, v)/z
    conditional = sum(q[i]*np.sum(deal*(weights[i]*likelihood[i]/q[i])[None]*v[i], axis=1)/z for i in range(3))
    np.testing.assert_allclose(conditional, direct, atol=1e-14)
    np.testing.assert_allclose(reach, weights@likelihood)
    assert np.all(q > 0)


def test_opening_attack_against_p2_uses_exact_full_trace():
    search = small_game()
    root = torch.full((1, 10), .1)
    opening = search.solve(-1, 0, root, root, 8, trace=True, values=False)['trace']
    avg = (opening*torch.arange(1, 9)[:, None, None]/36).sum(0).double().numpy()
    attacker = IntegratedD1(IntegratedPopulation(search, 1, 8, 3))
    choices = attacker.choices([0])[0]
    q = np.full((10, 6), -np.inf)
    tree = search.tree(-1, 0)
    d, truth = search.d.double().numpy(), search.t.numpy()
    for a in range(5):
        node = tree.masks.index(1 << a)
        off, degree = int(tree.offsets[node]), int(tree.degrees[node])
        for hand in range(10):
            value = 0.
            for y in range(10):
                for edge in range(off, off+degree):
                    col = int(tree.column[edge])
                    payoff = truth[hand, y, a] if col == 0 else 1-truth[hand, y, col-1]
                    value += d[hand, y]*avg[edge, y]*payoff
            q[hand, a+1] = value/d[hand].sum()
    np.testing.assert_allclose(attacker.q[0], q, atol=1e-7)
    np.testing.assert_array_equal(choices, q.argmax(1))


def test_conditional_opening_call_and_forced_reply_are_exact():
    search = small_game()
    attack = IntegratedD1(IntegratedPopulation(search, 0, 8, 3))
    attack.choices([1, 2, 4, 8, 16])
    pop = attack.population
    for c in range(5):
        hid = 1 << c
        reach = pop.exact_reach[hid]
        mass = search.d.numpy()*reach[None]
        den = mass.sum(1)
        supported = den > 0
        call = (mass*(1-search.t[:, :, c].numpy())).sum(1)/np.maximum(den, 1e-300)
        np.testing.assert_allclose(attack.q[hid][supported, 0], call[supported], atol=1e-12)
        if c < 4:
            exact = (mass*search.t[:, :, 4].numpy()).sum(1)/np.maximum(den, 1e-300)
            np.testing.assert_allclose(attack.q[hid][supported, 5], exact[supported], atol=1e-12)


def test_exhaustive_first_response_matches_independent_nested_enumeration():
    from scripts.pbs18_value_v2 import valid_range
    search = small_game()
    updates = 8
    pop = IntegratedPopulation(search, 0, updates, updates, enumerate_opening=True)
    attack = IntegratedD1(pop)
    attack.choices([1])
    opening = pop.opening_trace()
    weights = torch.arange(1, updates+1).double()/36
    first = opening[:, pop.opening_edge(0, 1)]
    mass = search.d.double()[None]*first.double()[:, None, :]*weights[:, None, None]
    den = mass.sum((0, 2))
    root = torch.full((updates, 10), .1)
    for claim in (1, 2, 3):
        other = opening[:, pop.opening_edge(1, claim+1)]
        xx, yy = valid_range(root*first), valid_range(root*other)
        tree = search.tree(claim, 0)
        trace = search.solve(claim, 0, xx, yy, updates, trace=True, values=False)['trace'].reshape(updates, updates, tree.e, 10)
        mean = (trace.double()*weights[:, None, None, None]).sum(0)
        value = torch.zeros(updates, 10, 10, dtype=torch.float64)
        for edge in range(int(tree.degrees[0])):
            col = int(tree.column[edge])
            payoff = search.t[:, :, claim] if col == 0 else 1-search.t[:, :, col-1]
            value += mean[:, edge, None, :]*payoff
        expected = (mass*value).sum((0, 2))/den.clamp_min(1e-300)
        np.testing.assert_allclose(attack.q[1][:, claim+1], expected.numpy(), atol=2e-7)


def test_own_reach_ignores_opponent_modeled_likelihood():
    search = small_game()
    for seat, before, after in ((0, 1, 3), (1, 3, 7)):
        pop = IntegratedPopulation(search, seat, 8, 8)
        pop.ensure_states([after])
        torch.testing.assert_close(pop.states[before][2], pop.states[after][2], atol=0, rtol=0)


def test_cache_resume_freezes_choices_and_rejects_wrong_identity(tmp_path):
    search = small_game()
    path = tmp_path/'queries.sqlite'
    store = QueryStore(path, {'id': 'a'})
    first = IntegratedD1(IntegratedPopulation(search, 0, 8, 8, store=store))
    want = first.choices([1, 7])
    store.close()
    first.population.store = None
    store = QueryStore(path, {'id': 'a'})
    second = IntegratedD1(IntegratedPopulation(search, 0, 8, 8, store=store))
    np.testing.assert_array_equal(second.choices([1, 7]), want)
    assert second.population.mean_search.rows == 0
    # A new descendant rebuilds latent blocks from the persisted states.
    np.testing.assert_array_equal(second.choices([19]), first.choices([19]))
    store.close()
    with pytest.raises(ValueError, match='fingerprint'):
        QueryStore(path, {'id': 'wrong'})


def test_injected_attacker_scores_independent_defender_randomness():
    from scripts.pbs30_range_eval import evaluate_ranges
    search = small_game()
    attacks = [IntegratedD1(IntegratedPopulation(search, s, 4, 4)) for s in (0, 1)]
    result = evaluate_ranges(search, 4, 4, 64, 120, lambda **kw: None, attackers=attacks, batch=32)
    assert result['complete']
    assert all(s['games'] == 64 for s in result['seats'])
