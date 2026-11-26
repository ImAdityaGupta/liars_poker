import torch
from types import SimpleNamespace
from tests.test_pbs_sog import toy
from scripts.pbs_sog_matrix_value import MatrixValue,MatrixSearch
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue,ChoiceMatrixLeaf
from scripts.pbs_sog_call_search import DirectCallLeaf


@torch.no_grad()
def test_matrix_two_heads_match_independent_payoff_and_zero_sum():
    d,t,x,y=toy();net=MatrixValue(d,t);net.correction.normal_(std=.2);net.prepare()
    for actor in (0,1):
        last=torch.tensor([1]);p=net.predict(last,x,y,torch.tensor([actor])).chunk(2,1)
        u=(net.call_utility[1]+net.correction[1]).clamp(-1,1)*d
        utility=u if actor==0 else -u.T
        torch.testing.assert_close(p[0],(utility*y[0]).sum(1)[None]/(y@d.T))
        torch.testing.assert_close(p[1],-(utility*x[0,:,None]).sum(0)[None]/(x@d))
        payoff=net.call_payoff if actor==0 else net.call_payoff.transpose(1,2)
        leaf=DirectCallLeaf(SimpleNamespace(deal=d,call_payoff=payoff),last,actor)
        for seat,mass in [(0,y@d.T),(1,x@d)]:torch.testing.assert_close(leaf.value(x,y,seat),p[seat]*mass)
        torch.testing.assert_close((p[0]*x*(y@d.T)).sum(),-(p[1]*y*(x@d)).sum())


@torch.no_grad()
def test_matrix_search_backups_match_scalar_leaf_game():
    d,t,x,y=toy();net=MatrixValue(d,t);net.correction.normal_(std=.2);net.prepare()
    q=MatrixSearch(d,t,net,updates=100,passes=0,terminal_cutoff=0,graph=False).solve(0,x,y)
    tree=q.e.tree
    def value(i,j,n=0):
        actor=int(tree.actors[n]);last=int(tree.lasts[n])
        if int(tree.degrees[n])==0:
            u=(net.call_utility[last]+net.correction[last]).clamp(-1,1)
            return float(u[i,j] if actor==0 else -u[j,i])
        out=0.
        for edge in range(int(tree.offsets[n]),int(tree.offsets[n]+tree.degrees[n])):
            col=int(tree.column[edge]);p=float(q.p[actor][0,int(tree.local[edge]),i if actor==0 else j])
            v=(2*float(t[i,j,last])-1)*(1 if actor==1 else -1) if col==0 else value(i,j,int(tree.child[edge]))
            out+=p*v
        return out
    exact=d.new_tensor([[value(i,j) for j in range(3)] for i in range(3)])
    torch.testing.assert_close(q.values[0][:,0],(d*exact*y[0]).sum(1)[None])
    torch.testing.assert_close(q.values[1][:,0],-(d*exact*x[0,:,None]).sum(0)[None])


def test_choice_matrix_has_call_floor_matching_heads_and_envelope():
    d,t,x,y=toy();net=ChoiceMatrixValue(d,t);net.correction.data.normal_(std=.4);net.prepare()
    for actor in (0,1):
        xx=x.clone().requires_grad_();yy=y.clone().requires_grad_();last=torch.tensor([1])
        values=net.predict(last,xx,yy,torch.tensor([actor])).chunk(2,1)
        actor_factor,other_factor=(xx,yy) if actor==0 else (yy,xx)
        exact=net.call_utility[1]*d
        learned=(net.call_utility[1]+net.correction[1]).clamp(-1,1)*d
        # Independently enumerate the acting private hand's two actions.
        choose=[]
        for h in range(len(d)):
            choices=torch.stack(((exact[h]*other_factor[0]).sum(),(learned[h]*other_factor[0]).sum()))
            choose.append(int(choices[1]>=choices[0]))
        selected=torch.stack([learned[h] if choose[h] else exact[h] for h in range(len(d))])
        actor_value=(selected*other_factor[0]).sum(1)[None]/(other_factor@d.T)
        other_value=-(selected*actor_factor[0,:,None]).sum(0)[None]/(actor_factor@d)
        torch.testing.assert_close(values[actor],actor_value)
        torch.testing.assert_close(values[1-actor],other_value)
        assert torch.all(actor_value >= (exact*other_factor[0]).sum(1)[None]/(other_factor@d.T)-1e-12)
        masses=(yy@d.T,xx@d)
        f=(values[0]*xx*masses[0]).sum()
        gx,gy=torch.autograd.grad(f,(xx,yy),retain_graph=True)
        torch.testing.assert_close(gx,values[0]*masses[0])
        torch.testing.assert_close(-gy,values[1]*masses[1])
        torch.testing.assert_close(f,-(values[1]*yy*masses[1]).sum())
        for padded in (True,False):
            leaf=ChoiceMatrixLeaf(net,last,actor);leaf.padded=padded
            for seat in (0,1):torch.testing.assert_close(leaf.value(xx,yy,seat),values[seat]*masses[seat])
