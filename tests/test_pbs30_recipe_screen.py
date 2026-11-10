import torch
from scripts.pbs18_core import game18, Tree
from scripts.pbs30_runtime import Engine
from scripts.pbs30_recipe_screen import RecipeValue, RecipeSearch, SupportTree, QueryReservoir, label_queries, mix_data


def model(bounded=False):
    d, t, c = game18()
    return d, t[:, :, :5], RecipeValue(d, t[:, :, :5], c, width=16, bounded=bounded)


def test_joint_bound_preserves_zero_sum_and_counterfactual_hands():
    torch.set_num_threads(1)
    d, t, net = model(True)
    with torch.no_grad():
        net.trunk[-1].weight.mul_(50)
        net.trunk[-1].bias.mul_(50)
    x = torch.rand(8, len(d)); x[:, 0] = 0; x /= x.sum(1, keepdim=True)
    y = torch.rand_like(x); y /= y.sum(1, keepdim=True)
    a, b = net(torch.ones(8, dtype=torch.long), x, y, torch.arange(8)%2)
    m0, m1 = net.marginals(x, y)
    assert float(a.abs().max()) <= 1.000001 and float(b.abs().max()) <= 1.000001
    torch.testing.assert_close((a*m0).sum(1)+(b*m1).sum(1), torch.zeros(8), atol=2e-6, rtol=0)
    assert bool((a[:, 0] != 0).any())  # zero own reach is not undefined
    (a.square().mean()+b.square().mean()).backward()
    assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in net.parameters())


def test_support_regret_values_are_intended_action_payoffs():
    d, t, _ = model()
    tree = SupportTree(d, t, -1, 0, depth=2, epsilon=.1)
    q = torch.randn(2, tree.e, tree.h)
    got = tree.regret_q(q)
    for node in range(tree.n):
        edges = (tree.parent == node).nonzero().flatten()
        if len(edges):
            expected = .9*q[:, edges]+.1*q[:, edges].mean(1, keepdim=True)
            torch.testing.assert_close(got[:, edges], expected)
    policy = tree.normalize_strategy(torch.relu(q))
    assert bool((policy >= .1*tree.uniform-1e-7).all())
    torch.testing.assert_close(tree.normalize_average(policy), policy)


def test_zero_epsilon_is_identical_and_full_support_survives_search():
    torch.set_num_threads(1)
    d, t, net = model()
    x = torch.full((2, len(d)), 1/len(d))
    ordinary = Engine(Tree(d, t, -1, 0, depth=2), net, 2, graph=False)
    unchanged = Engine(SupportTree(d, t, -1, 0, depth=2, epsilon=0), net, 2, graph=False)
    a, b = ordinary.run(x, x, 6), unchanged.run(x, x, 6)
    torch.testing.assert_close(a['sampled_policy'], b['sampled_policy'], atol=0, rtol=0)
    supported = Engine(SupportTree(d, t, -1, 0, depth=2, epsilon=.001), net, 2, graph=False)
    p = supported.run(x, x, 6)['sampled_policy']
    assert bool((p > 0).all())
    for seat in supported.tree.reaches(p, x, x):
        assert bool((seat > 0).all())


def test_query_reservoir_gets_independently_solved_labels():
    torch.set_num_threads(1)
    d, t, net = model()
    search = RecipeSearch(d, t, net, graph=False, canonical_batch=4, epsilon=.001)
    x = torch.full((4, len(d)), 1/len(d))
    result = search.solve(-1, 0, x, x, 4)
    reservoir = QueryReservoir(capacity=3)
    reservoir(search.tree(-1, 0), result['sampled_policy'], x, x)
    query = reservoir.take(3)
    assert len(query['last']) == 3 and 'v0' not in query
    before = search.calls
    labels = label_queries(search, query, updates=4)
    assert search.calls > before
    assert torch.isfinite(labels['v0']).all()
    merged = mix_data(labels, labels)
    assert float(merged['count'][:3].sum()) == float(merged['count'][3:].sum())
