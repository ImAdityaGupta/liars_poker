import pytest
import torch
from scripts.pbs_rectangular_search import PublicTree, RectEngine, RectHalfLeaf, compact_root
from scripts.pbs_recursive_growth import grow_search, FullHandRows
from scripts.pbs_selective_frontier import SelectiveFrontierTree
from scripts.pbs_half_direct_fast import SeatHalfEngine
from scripts.pbs_compact_hands import compact_game
from scripts.pbs_half_call_baseline import best_action_then_call
from tests.test_pbs_block_response_service import small_search


def packed(tree, policies):
    result = policies[0].new_empty(len(policies[0]), tree.e, policies[0].shape[-1])
    for s in (0, 1): result[:, tree.seat_edges[s]] = policies[s]
    return result


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('actor', [0, 1])
@pytest.mark.parametrize('band', [1, 4])
def test_rectangular_half_matches_explicit_conditional_policy(device, actor, band):
    if device == 'cuda' and not torch.cuda.is_available(): pytest.skip('No CUDA')
    torch.manual_seed(1918); d = torch.rand(3, 5, device=device, dtype=torch.float64)
    truth = torch.randint(2, (3, 5, 7), device=device).double()
    x = torch.rand(4, 3, device=device, dtype=torch.float64); y = torch.rand(4, 5, device=device, dtype=torch.float64)
    x[0] = 0; y[1] = 0; last = torch.tensor([1, 2, 3, 4], device=device)
    leaf = RectHalfLeaf(d, truth, last, actor, band=band)
    call = (1-2*truth.permute(2, 0, 1))*d[None]
    for i, claim in enumerate(last.tolist()):
        a, b = x[i:i+1], y[i:i+1]
        mass = (b@d.T, a@d)
        from scripts.pbs18_value_v2 import valid_range
        baseline = best_action_then_call(d, call, claim, valid_range(a), valid_range(b), actor)
        immediate = ((1-2*actor)*(b@call[claim].T), -(1-2*actor)*(a@call[claim]))
        for seat in (0, 1):
            expected = .5*(baseline[seat]*mass[seat]+immediate[seat])
            torch.testing.assert_close(leaf.value(x, y, seat)[i:i+1], expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('actor', [0, 1])
def test_full_square_solver_matches_legacy_iterates_and_beliefs(device, actor):
    if device == 'cuda' and not torch.cuda.is_available(): pytest.skip('No CUDA')
    s = small_search(); d, t = s.d.to(device).double(), s.t.to(device).double()
    net = s.net.to(device=device, dtype=torch.float64); net.zero_residual = True
    old_tree = SelectiveFrontierTree(d, t, 0, actor, extensions=[3, 5, 9])
    tree = PublicTree(t.shape[-1], 0, actor, device, extensions=[3, 5, 9])
    assert tree.masks == tuple(old_tree.masks)
    for key in ('parent', 'child', 'column', 'boundary', 'offsets', 'degrees'):
        torch.testing.assert_close(getattr(tree, key), getattr(old_tree, key), check_dtype=False)
    x = d.new_tensor([[.2, .3, .5], [.6, .1, .3]]); y = d.new_tensor([[.4, .1, .5], [.1, .7, .2]])
    draws = torch.tensor([7, 11], device=device)
    old = SeatHalfEngine(old_tree, net, 2, graph=device == 'cuda', stable_numerics=True)
    new = RectEngine(tree, d, t, 2, graph=device == 'cuda')
    a = old.run(x, y, 12, draws, trace=True)
    b = new.run(x, y, 12, draws, trace=True)
    for key in ('sampled_policy', 'belief_policy'):
        torch.testing.assert_close(packed(tree, b[key]), a[key], rtol=1e-8, atol=1e-8)
    for i in range(12):
        torch.testing.assert_close(packed(tree, b['trace'][i]), a['trace'][i], rtol=1e-8, atol=1e-8)
        torch.testing.assert_close(packed(tree, b['belief_trace'][i]), a['belief_trace'][i], rtol=1e-8, atol=1e-8)
    for v, expected in zip(new.values(), a['values']): torch.testing.assert_close(v, expected, rtol=1e-8, atol=1e-8)
    replay = new.run(x, y, 12, draws, trace=False)
    for key in ('sampled_policy', 'belief_policy'):
        torch.testing.assert_close(packed(tree, replay[key]), a[key], rtol=1e-8, atol=1e-8)


def test_recursive_tree_can_extend_to_six_and_matches_dense_when_full():
    tr = PublicTree(9, 0, 0, 'cpu')
    e2 = [tr.masks[i] for i in tr.boundary.tolist()]
    four = PublicTree(9, 0, 0, 'cpu', extensions=e2)
    e4 = [four.masks[i] for i in four.boundary.tolist()]
    six = PublicTree(9, 0, 0, 'cpu', extensions=e2+e4)
    dense = PublicTree(9, 0, 0, 'cpu', base_depth=6)
    assert six.masks == dense.masks
    for key in ('parent', 'child', 'column', 'boundary'): torch.testing.assert_close(getattr(six, key), getattr(dense, key))
    mixed = PublicTree(9, 0, 0, 'cpu', extensions=[3, 15])
    assert {mixed.masks[i].bit_count() for i in mixed.boundary.tolist()} == {2, 4, 6}


def test_compression_rectangular_lifting_retains_full_beliefs_and_all_legal_rows():
    s = small_search(); x = torch.tensor([[.00001, .29999, .7]]); y = torch.tensor([[.8, .19999, .00001]])
    before = x.clone(), y.clone()
    d, t, a, b, m = compact_root(s.d, s.t, x, y, .001)
    assert bool((m['discarded_mass'] <= .001).all())
    tree = PublicTree(t.shape[-1], 0, 0, 'cpu', extensions=[3, 15])
    engine = RectEngine(tree, d, t, graph=False); result = engine.run(a, b, 12)
    for key in ('sampled_policy', 'belief_policy'):
        lifted = FullHandRows(tree, result[key], m, s.d, s.t, x, y).rows(torch.arange(tree.e))
        for node in range(tree.n):
            off, n = int(tree.offsets[node]), int(tree.degrees[node])
            if n: torch.testing.assert_close(lifted[:, off:off+n].sum(1), torch.ones(1, 3))
        for seat, name in ((0, 'p1'), (1, 'p2')):
            torch.testing.assert_close(lifted[:, tree.seat_edges[seat]][:, :, m[name]], result[key][seat])
    torch.testing.assert_close(x, before[0]); torch.testing.assert_close(y, before[1])


def test_zero_own_reach_still_allows_deviation_expansion_and_batched_mass_bound():
    s = small_search(); tr = PublicTree(s.t.shape[-1], 0, 0, 'cpu')
    truth = torch.zeros_like(s.t); truth[:, :, :2] = 1
    x = torch.tensor([[.2, .3, .5]]); e = RectEngine(tr, s.d, truth, graph=False); e.run(x, x, 8)
    # Force P1 always to CALL in the average strategy, including zero weight on raises.
    edges = torch.where(tr.parents[0] == 0)[0]; e.sums[0][:, edges] = 0; e.sums[0][:, edges[0]] = 1
    e.sums[1].fill_(1)  # Opponent has positive raise probability after the good deviation.
    reach, deviation = e.frontier_scores(True)
    assert float(reach.max()) == 0 and float(deviation.max()) > 0
    xx = torch.tensor([[.00001, .49999, .5], [.5, .49999, .00001]])
    _, _, _, _, mapping = compact_root(s.d, s.t, xx, xx.flip(0), .001)
    assert bool((mapping['discarded_mass'] <= .001+1e-12).all())


@pytest.mark.parametrize('base', [2, 4])
def test_growth_reuses_full_action_tree_and_supports_recursive_depth(base):
    s = small_search(); x = torch.ones(1, 3)/3
    r = grow_search(s.d, s.t, x, x, 0, 0, base_depth=base, max_depth=6,
        selection_updates=4, passes=3, added_edges=1000, updates=8, graph=False)
    assert r['metrics']['depth'] >= 4
    tr = r['engine'].tree
    for node in range(tr.n):
        n, off, last = int(tr.degrees[node]), int(tr.offsets[node]), int(tr.lasts[node])
        if n: assert tr.column[off:off+n].tolist() == [0]+list(range(last+2, tr.k+1))


def test_playable_adapter_preserves_block_and_canonical_private_draw():
    from scripts.pbs_compact_block_search import CompactBlockSearch
    s = small_search(); x = torch.tensor([[.00001, .29999, .7]]); y = torch.tensor([[.8, .19999, .00001]])
    policy = CompactBlockSearch(s, mass_budget=.001, selection_updates=4,
        added_edges=400, passes=2, terminal_cutoff=0, graph=False)
    before = x.clone(), y.clone(); draw = torch.tensor([7])
    result = policy.solve(0, 0, x, y, 32, draw)
    tree = policy.tree(0, 0); policy.clear()
    assert policy.tree(0, 0) is tree and policy.last_metrics['executed_final_updates'] == 7
    full = grow_search(s.d, s.t, x, y, 0, 0, mass_budget=.001, selection_updates=4,
        added_edges=400, passes=2, updates=32, draws=draw, graph=False)
    for key in ('sampled_policy', 'belief_policy'):
        expected = FullHandRows(full['engine'].tree, full[key], full['mapping'], s.d, s.t, x, y).rows(torch.arange(tree.e))
        torch.testing.assert_close(result[key], expected)
    torch.testing.assert_close(x, before[0]); torch.testing.assert_close(y, before[1])


def test_rectangular_terminal_game_bound_against_exact_full_best_responses():
    from scripts.pbs_terminal_memory import terminal_certificate
    from scripts.pbs_call_depth import CallTree
    s = small_search(); d, truth = s.d.double(), s.t.double()
    x = d.new_tensor([[.00001, .00001, .99998]]); y = d.new_tensor([[.8, .19999, .00001]])
    cd, ct, cx, cy, mapping = compact_root(d, truth, x, y, .001)
    assert tuple(cd.shape) == (1, 2)
    tr = PublicTree(truth.shape[-1], 2, 0, 'cpu', base_depth=6)
    engine = RectEngine(tr, cd, ct, graph=False); result = engine.run(cx, cy, 64)
    assert not len(tr.boundary)
    full = CallTree(d, truth, 2, 0, depth=8)
    lifted = FullHandRows(tr, result['average'], mapping, d, truth, x, y).rows(torch.arange(tr.e))
    cert = terminal_certificate(full, lifted, x, y)
    vals = engine.values(br=True); mass = (cx*(cy@cd.T)).sum(1)
    kept_gap = ((vals[0]*cx*(cy@cd.T)).sum(1)+(vals[1]*cy*(cx@cd)).sum(1))/(2*mass)
    delta = mapping['discarded_mass']
    assert float(cert['gap_percent']) <= float(100*(delta+(1-delta)*kept_gap))+1e-8
