"""Conditional scorer parity at the root and an analytic non-root test."""
import torch,json
from scripts.evaluate_six_frontier import cached_players
from scripts.pbs_frozen_matches import evaluate
from scripts.pbs_matrix_action_control import MatrixActionControl
from scripts.pbs_minraise_d1 import MinRaiseD1
from scripts.pbs_six_frontier_study import OUT,atomic

@torch.no_grad()
def main():
    d,t,net,ps,ident=cached_players();control=MatrixActionControl(t,net.experts)
    policies={'six':ps,'N0':[MinRaiseD1(ps[1],0),MinRaiseD1(ps[0],0)]}
    tasks=[dict(left='six',right='N0',seat=i%2,index=i,seed=2026120103+i*99991) for i in range(4)]
    first=[];second=[];u=torch.full((len(d),),1/len(d))
    evaluate(tasks,policies,d,t,control,first.append,lambda **v:None)
    evaluate(tasks,policies,d,t,control,second.append,lambda **v:None,
        initial=[dict(history=0,x=u,y=u) for _ in tasks])
    a={r['index']:r for r in first};b={r['index']:r for r in second}
    for i in a:
        assert a[i]['actions']==b[i]['actions']
        assert abs(a[i]['controlled']-b[i]['controlled'])<1e-9
    class Calls:
        def tensor_probabilities(self,hs,actor):
            p=d.new_zeros(len(hs),len(d),t.shape[-1]+1);p[:,:,0]=1;return p
    policies={'six':[Calls(),Calls()],'N0':[Calls(),Calls()]};torch.manual_seed(12901)
    for depth in (1,2,3):
        history=(1<<depth)-1;initial=[];expected={};got=[]
        for row in tasks:
            x=torch.rand(len(d),device=d.device);y=torch.rand_like(x);x/=x.sum();y/=y.sum()
            initial.append(dict(history=history,x=x,y=y));j=d.double()*x.double()[:,None]*y.double()[None,:];j/=j.sum()
            p1=(j*(t[:,:,depth-1] if depth%2 else 1-t[:,:,depth-1])).sum()
            expected[row['index']]=float(p1 if row['seat']==0 else 1-p1)
        evaluate(tasks,policies,d,t,control,got.append,lambda **v:None,initial=initial)
        for row in got:assert abs(row['controlled']-expected[row['index']])<1e-8
    result=dict(passed=True,root_paths_identical=4,analytic_nonroot_scores=12)
    atomic(OUT/'conditional_check.json',result);print(json.dumps(result))

if __name__=='__main__':main()
