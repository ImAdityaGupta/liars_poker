import torch
from scripts.probe_pbs_sog_avg_teachers import AvgTeacherEngine
from scripts.pbs_sog import SOGEngine
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_sog_call_search import DirectCallLeaf
from tests.test_pbs_sog import toy
from types import SimpleNamespace

@torch.no_grad()
def test_avg_teacher_matches_current_for_linear_call_leaf():
    d,t,x,y=toy();tree=GSGTree(3,-1,0,'cpu',2);out=[]
    for cls in (SOGEngine,AvgTeacherEngine):
        e=cls(tree,d,t,graph=False)
        e.leaf=DirectCallLeaf(SimpleNamespace(deal=d,call_payoff=(1-2*t.permute(2,0,1))*d[None]),tree.lasts[tree.boundary],0)
        e.configure(x,y);e.advance(100)
        out.append([v.clone() for v in (*e.reg,*e.sums,*e.inspect()[2])])
    for a,b in zip(*out):torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-10)

@torch.no_grad()
def test_avg_inspection_does_not_modify_difference_history():
    d,t,x,y=toy();tree=GSGTree(3,-1,0,'cpu',2);e=AvgTeacherEngine(tree,d,t,graph=False)
    e.configure(x,y);e.advance(10);old=[v.clone() for v in e.previous]
    e.inspect()
    for a,b in zip(old,e.previous):torch.testing.assert_close(a,b,rtol=0,atol=0)
