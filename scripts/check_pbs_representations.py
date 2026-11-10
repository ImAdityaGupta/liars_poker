"""Meaningful numerical gates for representation changes and baseline evaluation."""
import os,sys,json,argparse,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_representation import make_model,compact_state
from scripts.pbs_representation_runtime import RepresentationEngine
from scripts.pbs_representation_baseline import evaluate_fixed_policy
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs18_core import normalize


def main(device):
    torch.set_num_threads(1);torch.manual_seed(29113);torch.set_float32_matmul_precision('highest')
    d,t,c=game55(device);h=len(c);rows=[]
    x=torch.rand(7,h,device=device).square();y=torch.rand_like(x).square()
    x[0,:]=0;x[0,9]=1;y[1,:20]=0
    last=torch.tensor([-1,0,18,40,61,66,68],device=device);actor=torch.tensor([0,1,0,1,0,1,0],device=device)
    for kind in ('base','structured','shared','mean','shared_mean','scaled','density','rational','augmented_density','pow2_scaled','conditional_shared','augmented_conditional'):
        net=make_model(d,t,c,dict(kind=kind,baseline='call'))
        pred=net.nonterminal(last,x,y,actor);ref=SeatValue(d,t,c).to(device).call_values(last,normalize(x),normalize(y),actor)
        error=max(float((a-b).abs().max()) for a,b in zip(pred,ref));assert error<2e-5,(kind,error)
        if net.conditional:
            xx,yy=normalize(x),normalize(y);features=net.features(last,xx,yy,actor)[0]
            cond=features[:,-20*h:-2*h].reshape(len(x),2,h,9)
            ff=torch.cat((c/4,net.hand_summary[:,-3:]),1)
            for row,own in ((0,9),(2,73),(5,192)):
                for seat in (0,1):
                    wt=(d[own]*yy[row] if seat==0 else d[:,own]*xx[row]);expected=(wt[:,None]*ff).sum(0)/wt.sum().clamp_min(1e-30)
                    assert float((cond[row,seat,own]-expected).abs().max())<2e-6
        # Populate nonzero residuals, then check both seat identity and fresh
        # composition remain valid under sparse beliefs and arbitrary actor.
        with torch.no_grad():
            for p in net.trunk.parameters():p.add_(.01*torch.randn_like(p))
        v=net.nonterminal(last,x,y,actor);m=net.marginals(normalize(x),normalize(y))
        zero=float(sum((a*b).sum(1) for a,b in zip(v,m)).abs().max())
        assert zero<2e-6 and max(float(a.abs().max()) for a in v)<=1.00001
        loss=sum(a.square().mean() for a in v);loss.backward()
        assert all(bool(torch.isfinite(p.grad).all()) for p in net.parameters() if p.grad is not None)
        clone=make_model(d,t,c,net.config(),net.state_dict())
        assert all(torch.equal(a,b) for a,b in zip(v,clone.nonterminal(last,x,y,actor)))
        compact=make_model(d,t,c,net.config(),compact_state(net))
        assert all(torch.equal(a,b) for a,b in zip(v,compact.nonterminal(last,x,y,actor)))
        with torch.no_grad():
            for a in (0,1):
                tree=SharedMassTree(d,t,64,a,depth=2)
                eager=RepresentationEngine(tree,net,2,values=True,graph=False,refresh=4)
                rx=torch.rand(len(eager.leaf_last),h,device=device);ry=torch.rand_like(rx)
                actual=eager.direct_values((rx,ry),0);expected=net.counterfactual(eager.leaf_last,rx,ry,a)
                err=max(float((q-r).abs().max()) for q,r in zip(actual,expected));assert err<2e-7,(kind,a,err)
                if device=='cuda':
                    graph=RepresentationEngine(tree,net,2,values=True,graph=True,refresh=4)
                    q=eager.run(normalize(x[:2]),normalize(y[:2]),64)
                    r=graph.run(normalize(x[:2]),normalize(y[:2]),64)
                    diff=max(float((q[k]-r[k]).abs().max()) for k in ('sampled_policy','belief_policy'))
                    assert diff<2e-5,(kind,a,diff)
                del eager,tree
        rows.append(dict(kind=kind,initial_call_error=error,zero_sum_error=zero))
    # Uniform legal fixed policy. Exact DP versus independent recursive
    # enumeration for the last three claims and both player identities.
    policy=d.new_zeros((70,h,70))
    for last in range(-1,69):
        policy[last+1,:,last+2:]=1
        policy[last+1,:,0]=float(last>=0)
        policy[last+1]/=policy[last+1].sum(-1,keepdim=True)
    payoff=evaluate_fixed_policy(d,t,policy)
    def scalar(last,actor,i,j):
        p=policy[last+1,i if actor==0 else j]
        value=float(p[0]*(1-2*actor)*(1-2*t[i,j,last])) if last>=0 else 0.
        for claim in range(last+1,69):value+=float(p[claim+1])*scalar(claim,1-actor,i,j)
        return value
    for i,j in ((0,80),(12,177),(61,135)):
        for a in (0,1):
            value=scalar(65,a,i,j)*float(d[i,j]);assert abs(float(payoff[a,66,i,j])-value)<1e-8
    net=make_model(d,t,c,dict(kind='mean',baseline='policy'));net.baseline_payoff.copy_(payoff)
    with torch.no_grad():
        for a in (0,1):
            tree=SharedMassTree(d,t,64,a,depth=2);e=RepresentationEngine(tree,net,2,graph=False)
            rx=torch.rand(len(e.leaf_last),h,device=device);ry=torch.rand_like(rx)
            q=e.direct_values((rx,ry),0);r=net.counterfactual(e.leaf_last,rx,ry,a)
            assert max(float((u-v).abs().max()) for u,v in zip(q,r))<2e-7
    print(json.dumps(dict(device=device,passed=True,representations=rows,fixed_policy_dp='passed')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');a=p.parse_args();main(a.device)
