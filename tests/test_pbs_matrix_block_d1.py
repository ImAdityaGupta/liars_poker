import numpy as np
import pytest
import torch
from scripts.pbs_matrix_block_d1 import MatrixD1Search,MatrixPopulation,MatrixScoringRows,observe_matrix,pack_rows
from scripts.pbs_general_d1_eval import initial,play,PacketRows
from scripts.pbs_block_response_service import BlockD1
from scripts.pbs_general_block_response import Packet
from tests.test_pbs_matrix_blocks import fixture


def test_event_explicit_fields_override_current_trajectory(tmp_path,monkeypatch):
    from scripts import run_pbs_matrix_block_d1 as runner
    import json
    monkeypatch.setattr(runner,'OUT',tmp_path)
    monkeypatch.setattr(runner,'CONTEXT',dict(seat=0,index=2))
    runner.event(stage='evaluation',seat=1)
    assert json.loads((tmp_path/'status.json').read_text())['seat']==1


@torch.no_grad()
def test_current_iterate_moments_are_exact_not_arithmetic_policy_mean():
    d,t,x,y,net=fixture();search=MatrixD1Search(d,t,net,updates=16,graph=False)
    tr=search.tree(-1,0);e=search.engine(-1,0,1);expected=torch.zeros(1,tr.e,len(d),dtype=d.dtype)
    sampled={}
    def consume(it,_,p,b):
        reach=e.reaches(p,*e.ones)
        values=tuple(it*reach[s][:,tr.parents[s]]*p[s] for s in (0,1))
        expected.add_(pack_rows(tr,values)/(16*17/2))
        sampled[it]=(pack_rows(tr,p),pack_rows(tr,b))
    e.stream(x,y,16,{it:None for it in range(1,17)},consume,raw_beliefs=True)
    packet=observe_matrix(search,-1,0,x,y,torch.tensor([11]))
    torch.testing.assert_close(packet.mean,expected,atol=1e-12,rtol=1e-10)
    torch.testing.assert_close(packet.sampled,sampled[11][0],atol=0,rtol=0)
    torch.testing.assert_close(packet.belief,sampled[11][1],atol=0,rtol=0)


@torch.no_grad()
def test_d1_opening_matches_explicit_integrated_policy_and_no_draw_leakage():
    d,t,x,y,net=fixture();s=MatrixD1Search(d,t,net,updates=12,graph=False)
    base=observe_matrix(s,-1,0,x,y,torch.tensor([3]))
    # All current iterates are integrated regardless of the past-particle bank.
    other=observe_matrix(s,-1,0,x,y,torch.tensor([10]))
    for seat,hid in ((1,0),(0,1)):
        attackers=[BlockD1(MatrixPopulation(s,seat,pkt,[draw],particles=1,batch=2))
                   for pkt,draw in ((base,3),(other,10))]
        a,b=[att.choices([hid]) for att in attackers]
        np.testing.assert_array_equal(a,b)
        np.testing.assert_allclose(attackers[0].q[hid],attackers[1].q[hid],atol=0)
        pop=attackers[0].population
        # Direct one-reply-then-CALL values with blocker-correct probabilities.
        mass=d.double()*torch.tensor(pop.reaches[hid])[None]
        mass/=mass.sum(1,keepdim=True)
        expected=torch.full((3,6),-torch.inf,dtype=torch.float64)
        last=hid.bit_length()-1
        if last>=0:expected[:,0]=(mass*(1-t[:,:,last])).sum(1)
        for claim in range(last+1,5):
            probs=torch.tensor(pop.probs[hid|(1<<claim)])
            for hand in range(3):
                expected[hand,claim+1]=sum(mass[hand,j]*(probs[j,0]*t[hand,j,claim]+
                    sum(probs[j,k+1]*(1-t[hand,j,k]) for k in range(5))) for j in range(3))
        np.testing.assert_allclose(attackers[0].q[hid],expected.numpy(),atol=1e-12)


@torch.no_grad()
def test_private_block_boundary_and_resumed_scorer_match():
    d,t,x,y,net=fixture();s=MatrixD1Search(d,t,net,updates=12,graph=False)
    bank=observe_matrix(s,-1,0,x,y,torch.tensor([1]))
    e=s.engine(-1,0,1);saved={}
    e.stream(x,y,8,{8:None},lambda it,_,p,b:saved.update(p=tuple(z.clone() for z in p),b=tuple(z.clone() for z in b)),raw_beliefs=True)
    rows=MatrixScoringRows(e.tree,saved['p'],saved['b'],s.topology(-1,0))
    for seat in (0,1):
        attack=BlockD1(MatrixPopulation(s,seat,bank,[1],particles=1,batch=4))
        state=initial(d,seat,25+seat)
        whole=play(s,attack,state,rows,0)
        partial=play(s,attack,state,rows,0,stop_ply=3)
        resumed=play(s,attack,partial) if not partial['done'] else partial
        assert whole['actions']==resumed['actions']
        assert whole['controls']==resumed['controls']
        torch.testing.assert_close(whole['joint'],resumed['joint'])
        torch.testing.assert_close(whole['x'],resumed['x'])
        # Query a boundary explicitly: belief policy, not sampled actions, is carried.
        root=15;attack.population.query([root])
        assert (root,0) in attack.population.states
        if seat==0:assert attack.population.observations>0
        from scripts.pbs18_value_v2 import valid_range
        xx=torch.full((1,3),1/3,dtype=d.dtype);yy=xx.clone()
        _,path,_=bank.topology.route(0,root)
        for actor,edge in path:
            ee=bank.topology.outgoing(bank.topology.parent[edge])
            b=bank.belief[0:1,ee];b=b/b.sum(1,keepdim=True)
            row=b[:,edge-int(bank.topology.offset[bank.topology.parent[edge]])]
            if actor==0:xx=valid_range(xx*row)
            else:yy=valid_range(yy*row)
        torch.testing.assert_close(attack.population.states[root,0][0],xx)
        torch.testing.assert_close(attack.population.states[root,0][1],yy)


@torch.no_grad()
@pytest.mark.parametrize('device',['cpu','cuda'])
def test_batched_moments_and_private_draws_match_single(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA required')
    d,t,x,y,net=fixture(device);s=MatrixD1Search(d,t,net,updates=32,graph=device=='cuda')
    xx=torch.cat((x,x.flip(-1)));yy=torch.cat((y,y.flip(-1)))
    batch=observe_matrix(s,0,1,xx,yy,torch.tensor([11,27]))
    for i,draw in enumerate((11,27)):
        solo=observe_matrix(s,0,1,xx[i:i+1],yy[i:i+1],torch.tensor([draw]))
        for name in ('mean','sampled','belief'):
            torch.testing.assert_close(getattr(batch,name)[i],getattr(solo,name)[0],rtol=1e-9,atol=1e-10)
