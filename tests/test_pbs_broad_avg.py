"""Independent arithmetic references for deeper CFR-AVG and odd-ply handoff."""
import torch
from scripts.pbs18_core import game18
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_representation_runtime import RepresentationEngine


def fixture():
    torch.set_num_threads(1); torch.manual_seed(712)
    d, t, c = game18(); d = d.float(); t = t.float(); c = c.float()
    net = SeatValue(d, t, c, width=32).float().eval()
    x = torch.rand(2, len(d), dtype=torch.float32); y = torch.rand_like(x)
    x[0, :3] = 0; y[1, 4:7] = 0
    return d, t, net, x/x.sum(1, keepdim=True), y/y.sum(1, keepdim=True)


@torch.no_grad()
def test_terminal_matches_ordinary_cfr():
    d, t, net, x, y = fixture()
    for actor in (0, 1):
        tree = SharedMassTree(d, t, 14, actor, depth=4, shared_calls=True)
        p = tree.uniform.expand(2, -1, -1).clone(); reg = torch.zeros_like(p); expected = []
        for it in range(16):
            expected.append(p.clone())
            for seat in (0, 1):
                r = tree.reaches(p, x, y); v, q = tree.backup(p, r)
                ix = (tree.actors[tree.parent] == seat).nonzero().flatten()
                reg[:, ix] = (reg[:, ix] + q[seat][:, ix] - v[seat][:, tree.parent[ix]]).clamp_min(0)
                p = tree.normalize_strategy(reg)
        got = BroadAvgEngine(tree, net, 2, refresh=1).run(x, y, 16, trace=True)
        torch.testing.assert_close(got['trace'], torch.stack(expected), atol=2e-5, rtol=2e-4)


@torch.no_grad()
def test_fixed_leaf_difference_identity_deeper():
    d, t, net, x, y = fixture(); d=d.double(); t=t.double(); x=x.double(); y=y.double()
    for actor in (0,1):
        for depth in (3,4):
            tree=SharedMassTree(d,t,10,actor,depth=depth,shared_calls=True)
            total=torch.zeros((2,tree.e,tree.h),dtype=d.dtype); previous=None
            weights=0.; ones=torch.ones_like(x)
            payoff=torch.randn(len(tree.boundary),tree.h,tree.h,dtype=d.dtype)*d
            for it in range(1,15):
                p=tree.normalize_strategy(torch.rand_like(total))
                r=tree.reaches(p,ones,ones)
                own=torch.where((tree.actors[tree.parent]==0)[None,:,None],r[0][:,tree.parent],r[1][:,tree.parent])
                total+=it*own*p; weights+=it
                avg=tree.normalize_strategy(total); ar=tree.reaches(avg,x,y); cr=tree.reaches(p,x,y)
                values=[torch.einsum('lij,blj->bli',payoff,ar[1][:,tree.boundary]),
                        -torch.einsum('lij,bli->blj',payoff,ar[0][:,tree.boundary])]
                direct=[torch.einsum('lij,blj->bli',payoff,cr[1][:,tree.boundary]),
                        -torch.einsum('lij,bli->blj',payoff,cr[0][:,tree.boundary])]
                for seat in (0,1):
                    diff=values[seat] if previous is None else (weights*values[seat]-(weights-it)*previous[seat])/it
                    torch.testing.assert_close(diff,direct[seat],atol=2e-16,rtol=1e-9)
                previous=values


@torch.no_grad()
def test_average_realizations_and_selected_profile():
    d, t, net, x, y = fixture()
    # Nonzero residual makes predictions belief dependent; compare accumulated
    # realization plans, not just per-infoset action means.
    net.trunk[-1].weight.normal_(0, .03)
    for actor in (0, 1):
        tree = SharedMassTree(d, t, 11, actor, depth=3, shared_calls=True)
        got = BroadAvgEngine(tree, net, 2, refresh=1).run(x, y, 12, draws=torch.tensor([3, 11]), trace=True)
        accumulated = [torch.zeros((2, tree.n, tree.h), dtype=d.dtype) for _ in (0, 1)]
        for i, (p, avg) in enumerate(zip(got['trace'], got['belief_trace']), 1):
            r = tree.reaches(p, x, y); ar = tree.reaches(avg, x, y)
            for seat in (0, 1):
                accumulated[seat] += i * r[seat]
                torch.testing.assert_close(ar[seat], accumulated[seat]/(i*(i+1)/2), atol=2e-7, rtol=2e-5)
        for row, it in enumerate((3, 11)):
            torch.testing.assert_close(got['sampled_policy'][row], got['trace'][it-1, row])
            torch.testing.assert_close(got['belief_policy'][row], got['belief_trace'][it-1, row])
        for v in got['values']: assert torch.isfinite(v).all() and v.abs().max() < 1.000001


@torch.no_grad()
def test_broad_two_ply_matches_specialized_avg():
    from scripts.pbs_seat_search import AvgEngine
    d, t, net, x, y = fixture(); net.trunk[-1].weight.normal_(0, .02)
    for actor in (0, 1):
        tree = SharedMassTree(d, t, 11, actor, depth=2, shared_calls=True)
        reference = AvgEngine(tree, net, 2, graph=False, refresh=4).run(x, y, 16, trace=True)
        got = BroadAvgEngine(tree, net, 2, refresh=4).run(x, y, 16, trace=True)
        torch.testing.assert_close(got['trace'].flatten(0, 1), reference['trace'], atol=3e-4, rtol=2e-3)
        torch.testing.assert_close(got['belief_trace'].flatten(0, 1), reference['belief_trace'], atol=3e-4, rtol=2e-3)
        for a, b in zip(got['values'], reference['values']): torch.testing.assert_close(a, b, atol=3e-4, rtol=2e-3)


@torch.no_grad()
def test_odd_block_evaluator_matches_same_policy_even_blocks():
    from scripts.pbs_broad_eval import evaluate_broad
    from scripts.pbs69_claim_order_eval import evaluate_claim_order
    d,t,_,_,_=fixture();t=t[:,:,:7]
    class Search:
        def __init__(self,depth):self.d=d;self.t=t;self.depth=depth;self.trees={};self.actors=[]
        def tree(self,last,actor):
            key=last,actor
            if key not in self.trees:self.trees[key]=SharedMassTree(d,t,last,actor,depth=2 if last<0 else self.depth,shared_calls=True)
            return self.trees[key]
        def solve(self,last,actor,x,y,updates,draws=None,values=True,trace=False):
            self.actors.append(actor);tree=self.tree(last,actor)
            w=torch.where(tree.column==0,.03,torch.exp(-.8*(tree.column-tree.lasts[tree.parent])))
            p=tree.normalize_strategy(w[None,:,None].expand(len(x),-1,len(d)))
            return dict(sampled_policy=p,belief_policy=p,values=(x*0,y*0),trace=p.repeat(updates,1,1) if trace else None,
                        belief_trace=p.repeat(updates,1,1) if trace else None)
    class Opponent:
        tag='fixed'
        def tensor_probabilities(self,histories,actor):
            assert all(h.bit_count()%2==actor for h in histories)
            p=d.new_zeros((len(histories),len(d),8))
            for i,h in enumerate(histories):
                last=h.bit_length()-1
                p[i,:,0]=.03 if last>=0 else 0
                for col in range(last+2,8):p[i,:,col]=torch.exp(torch.tensor(-.8*(col-last)))
            return p/p.sum(2,keepdim=True)
    odd=Search(3);even=Search(2);op=Opponent()
    a=evaluate_broad(odd,op,96,lambda **kw:None,updates=3,controls=False,seed=13)
    b=evaluate_claim_order(even,op,96,lambda **kw:None,updates=3,controls=False,seed=13)
    assert 1 in odd.actors
    torch.testing.assert_close(torch.tensor(a['scores']),torch.tensor(b['scores']),atol=1e-7,rtol=1e-6)


@torch.no_grad()
def test_shared_opening_stream_keeps_current_and_average_together():
    from scripts.pbs_broad_avg import BroadSearch
    d,t,net,_,_=fixture();net.trunk[-1].weight.normal_(0,.01)
    search=BroadSearch(d,t,net,opening_updates=6,deep_graph=False,refresh=4)
    root=d.new_full((1,len(d)),1/len(d));draws=torch.tensor([1,3,3,6]);seen={}
    reference=BroadAvgEngine(search.tree(-1,0),net,1,refresh=4).run(root,root,6,trace=True)
    def consume(ids,p,b):
        for i in ids.tolist():seen[i]=(p.clone(),b.clone())
    search.stream_opening(draws,6,consume)
    assert sorted(seen)==[0,1,2,3]
    for i,it in enumerate(draws):
        torch.testing.assert_close(seen[i][0],reference['trace'][it-1])
        torch.testing.assert_close(seen[i][1],reference['belief_trace'][it-1])
