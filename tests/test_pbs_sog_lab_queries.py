import torch
from types import SimpleNamespace
from scripts.pbs_sog import SOGSearch
from scripts.run_pbs_sog_small_cycles import sample_queries


def test_capture_keeps_counterfactual_only_queries_and_actual_fallback():
    torch.set_num_threads(1)
    d=torch.ones(3,3,dtype=torch.float64)
    t=torch.ones(3,3,8,dtype=torch.float64)
    x=torch.tensor([[.2,.3,.5]],dtype=torch.float64)
    q=SOGSearch(d,t,passes=0,updates=2,terminal_cutoff=0,graph=False).solve(3,x,x)
    # Force a valid query face: own reach zero, opponent reach positive.
    reach=[v.clone() for v in q.reach];node=q.e.tree.boundary[0]
    reach[0][:,node]=0;reach[1][:,node]=torch.tensor([.2,.3,.5])
    view=SimpleNamespace(e=q.e,history=q.history,reach=reach)
    before=[v.clone() for v in reach]
    rows=sample_queries(view,10000,19)
    history=q.history|(q.e.tree.masks[int(node)]<<(q.e.tree.last+1))
    selected=[r for r in rows if r['history']==history]
    assert len(selected)==1
    r=selected[0];assert r['source']=='cf_query' and r['joint_reach']==0
    torch.testing.assert_close(r['x'],torch.ones(3,dtype=torch.float64)/3)
    torch.testing.assert_close(r['y'],torch.tensor([.2,.3,.5],dtype=torch.float64))
    assert r['ply']==4 and r['actor']==0 and r['last']==history.bit_length()-1
    for a,b in zip(reach,before):torch.testing.assert_close(a,b,rtol=0,atol=0)
