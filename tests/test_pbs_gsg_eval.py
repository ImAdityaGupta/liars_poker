import numpy as np
import torch
from scripts.pbs_gsg_search import GSGSearch,GSGEngine,GSGTree
from scripts.pbs_gsg_eval import initial_state,BlockRows,play_block,linear_draw
from scripts.pbs_rectangular_search import compact_root
from tests.test_pbs_block_response_service import small_search


class Calls:
    def probabilities(self,history,actor,columns,device):
        z=torch.zeros(1,len(columns),3,device=device)
        z[:,0 if history else -1]=1
        return z


def test_streamed_whole_growing_block_matches_saved_private_iterate():
    s=small_search();x=torch.ones(1,3)/3
    g=GSGSearch(s.d,s.t,terminal_cutoff=0,selection_updates=4,graph=False)
    e,a,b,m,z=g.prepare(-1,0,x,x)
    saved=e.run(a,b,16,trace=True);result={}
    def consume(it,unused,p,q):
        rows=BlockRows(e.tree,p,q,m,s.d,s.t,x,x,raw_beliefs=True)
        state=initial_state(s.d,0,1234,16)
        result.update(play_block(s.d,s.t,rows,Calls(),state))
    e.stream(a,b,16,{7:None},consume,raw_beliefs=True)
    rows=BlockRows(e.tree,saved['trace'][6],saved['belief_trace'][6],m,s.d,s.t,x,x)
    expected=play_block(s.d,s.t,rows,Calls(),initial_state(s.d,0,1234,16))
    assert result['actions']==expected['actions'] and result['done']
    assert abs(result['score']-expected['score'])<1e-7
    torch.testing.assert_close(result['joint'],expected['joint'])


def test_streaming_can_cross_fourth_ply_without_resolving():
    s=small_search();x=torch.ones(1,3)/3
    tr=GSGTree(s.t.shape[-1],-1,0,'cpu',6)
    _,_,_,_,m=compact_root(s.d,s.t,x,x,0.)
    # Both players always take the smallest legal raise until forced CALL.
    p=[]
    for seat in (0,1):
        z=torch.zeros(1,len(tr.seat_edges[seat]),3)
        for parent in tr.decision_nodes[seat].tolist():
            off=int(tr.offsets[parent]);degree=int(tr.degrees[parent]);col=tr.column[off:off+degree]
            j=int(torch.where(col>0)[0][0]) if bool((col>0).any()) else 0
            z[:,int(tr.local[off+j])]=1
        p.append(z)
    class Raises:
        def probabilities(self,history,actor,columns,device):
            z=torch.zeros(1,len(columns),3);j=int(torch.where(columns>0)[0][0]) if bool((columns>0).any()) else 0
            z[:,j]=1;return z
    rows=BlockRows(tr,p,p,m,s.d,s.t,x,x)
    r=play_block(s.d,s.t,rows,Raises(),initial_state(s.d,0,342,16))
    assert r['history'].bit_count()==6 and not r['done']
    assert r['blocks']==1
