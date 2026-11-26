import torch
from scripts.pbs18_core import game18
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_strong_search import scheduled_updates, StrongBroadSearch


def test_budget_does_not_inherit_old_deep_cap():
    d,t,c=game18();net=SeatValue(d,t,c,width=16)
    search=StrongBroadSearch(d,t,net,opening_updates=512,deep_updates=512,deep_graph=False)
    assert [search.budget(last,4096) for last in (-1,0,22,23,47,48,68)] == [4096,4096,4096,2048,2048,512,512]
    assert search.budget(-1,32)==32


def test_shallow_solver_receives_capped_budget(monkeypatch):
    from scripts.pbs_broad_avg import BroadSearch
    d,t,c=game18();net=SeatValue(d,t,c,width=16)
    search=StrongBroadSearch(d,t,net,deep_graph=False)
    seen=[]
    def capture(self,last,actor,x,y,updates,*args,**kwargs):
        seen.append(updates);return updates
    monkeypatch.setattr(BroadSearch,'solve',capture)
    x=torch.ones(1,len(d))/len(d)
    search.solve(30,0,x,x,4096)
    search.solve(55,0,x,x,4096)
    assert seen==[2048,512]
