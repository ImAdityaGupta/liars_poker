import pytest
import torch
from scripts.pbs18_core import Tree
from scripts.pbs18_persistent import ExactCompletion, engine, grow, load_checkpoint, save_checkpoint, uniform_suffix_model
from scripts.pbs_gsg_search import GSGTree
from tests.test_pbs_sog import toy


def fixture(device='cpu', dtype=torch.float64):
    d, t, _, _ = toy(device, dtype)
    t = t.repeat(1, 1, 3)[:, :, :8].contiguous()
    net, matrix = uniform_suffix_model(d, t)
    return d, t, net, matrix


@torch.no_grad()
def test_uniform_matrix_is_exact_full_suffix():
    d, t, _, matrix = fixture()
    # One-hot deals enumerate both private hands, not just their expectation.
    x = torch.eye(len(d), dtype=d.dtype).repeat_interleave(len(d), 0)
    y = torch.eye(len(d), dtype=d.dtype).repeat(len(d), 1)
    for last in (0, 3, 7):
        tr = Tree(d, t, last, 0, shared_calls=True)
        p = tr.uniform.expand(len(x), -1, -1)
        v, _ = tr.backup(p, tr.reaches(p, x, y))
        actual = (v[0][:, 0]*x).sum(1).reshape_as(d)
        torch.testing.assert_close(actual, matrix[last]*d)


@torch.no_grad()
def test_growth_average_equals_explicit_average_of_completed_iterates():
    d, t, net, _ = fixture(); exact = ExactCompletion(d, t)
    e = engine(d, t, net); total = torch.zeros_like(exact.tree.uniform)
    ext = []; global_iteration = 0
    for stage in range(4):
        for _ in range(7):
            p = exact.policy(e, average=False)
            reach = exact.tree.reaches(p, *e.ones)
            own = torch.where(exact.tree.actors[exact.tree.parent][None,:,None] == 0,
                              reach[0][:, exact.tree.parent], reach[1][:, exact.tree.parent])
            global_iteration += 1
            total += global_iteration*own*p
            e.advance(1)
        expected = exact.tree.normalize_strategy(total)
        torch.testing.assert_close(exact.policy(e), expected, atol=2e-12, rtol=2e-11)
        if stage < 3:
            # Expand deep as well as wide, exercising an old continuation gate.
            candidates = [e.tree.masks[n] for n in e.tree.boundary.cpu().tolist()]
            ext += sorted(candidates, key=lambda h: (-h.bit_count(), h))[:2]
            e = grow(e, GSGTree(t.shape[-1], -1, 0, d.device, 2, ext))
            torch.testing.assert_close(exact.policy(e), expected, atol=2e-12, rtol=2e-11)
    e.close()


@torch.no_grad()
def test_reset_average_retains_identical_current_iterates():
    d, t, net, _ = fixture()
    a, b = engine(d, t, net), engine(d, t, net)
    ext = []
    for stage in range(3):
        a.advance(9); b.advance(9)
        for x, y in zip(a.p + a.reg + [a.choice_reg], b.p + b.reg + [b.choice_reg]):
            torch.testing.assert_close(x, y)
        ext += [a.tree.masks[int(a.tree.boundary[0])]]
        a = grow(a, GSGTree(t.shape[-1], -1, 0, d.device, 2, ext), 'persistent')
        b = grow(b, GSGTree(t.shape[-1], -1, 0, d.device, 2, ext), 'reset_average')
    a.close(); b.close()


@torch.no_grad()
def test_checkpoint_retains_regrets_and_average(tmp_path):
    d, t, net, _ = fixture(); ext = [3, 15]
    a = engine(d, t, net); a.advance(11)
    a = grow(a, GSGTree(t.shape[-1], -1, 0, d.device, 2, ext)); a.advance(7)
    path = tmp_path/'resume.pt'; save_checkpoint(path, a, ext)
    b, loaded_ext = load_checkpoint(path)
    assert ext == loaded_ext
    a.advance(8); b.advance(8)
    for key in ('reg', 'sums', 'frontier_sum', 'value_sum', 'p'):
        for x, y in zip(getattr(a, key), getattr(b, key)): torch.testing.assert_close(x, y)
    torch.testing.assert_close(a.choice_sum, b.choice_sum)
    a.close(); b.close()


@torch.no_grad()
def test_exact_matrix_surrogate_matches_completed_self_play():
    d, t, net, _ = fixture(); e = engine(d, t, net, [3, 15]); e.advance(30)
    exact = ExactCompletion(d, t)
    p, _, v, _ = e.inspect()
    expected = (v[0][:, 0]*e.base[0]).sum(1)/(e.base[0]*(e.base[1]@d.T)).sum(1)
    actual = exact.tree.evaluate(exact.policy(e), *e.base)['ev']
    torch.testing.assert_close(actual, expected)
    e.close()


@torch.no_grad()
def test_cuda_graph_growth_matches_eager():
    if not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    d, t, net, _ = fixture('cuda', torch.float32)
    a, b = engine(d, t, net), engine(d, t, net, graph=True)
    for ext in ([3], [3, 15]):
        a.advance(13); b.advance(13)
        a = grow(a, GSGTree(8, -1, 0, d.device, 2, ext))
        b = grow(b, GSGTree(8, -1, 0, d.device, 2, ext), graph=True)
    a.advance(17); b.advance(17)
    for key in ('p', 'sums', 'frontier_sum'):
        for x, y in zip(getattr(a, key), getattr(b, key)):
            torch.testing.assert_close(x, y, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(a.choice_sum, b.choice_sum, atol=2e-5, rtol=1e-4)
    a.close(); b.close()


@torch.no_grad()
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_evaluation_is_read_only(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    d,t,net,_=fixture(device,torch.float32);e=engine(d,t,net,[3,15],graph=device=='cuda');e.advance(19)
    state=[*e.p,*e.reg,*e.sums,*e.frontier_sum,e.choice_reg,e.choice_sum,e.choice_p,e.counter]
    before=[x.clone() for x in state]
    ExactCompletion(d,t).score(e);e.inspect();e.average()
    for x,y in zip(state,before):torch.testing.assert_close(x,y,rtol=0,atol=0)
    e.close()
