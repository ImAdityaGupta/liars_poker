"""Meaningful teacher-label checks independent of the large live policy."""
import numpy as np
import pytest
import torch
from tests.test_pbs_five_search import game
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_m_refit import freeze_average, backup_values, normalized_targets, proposal_scores, select_nodes, MatrixData, validated_replay


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('actor',[0,1])
@torch.no_grad()
def test_frozen_backup_matches_inspection(device,actor):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA required')
    torch.manual_seed(251125)
    d,t,x,y,net=game(device)
    if device=='cuda':d,t,x,y,net=d.float(),t.float(),x.float(),y.float(),net.float()
    e=LargeChoiceEngine(GSGTree(8,-1,actor,device,2,[3]),d,t,net=net,graph=False)
    e.configure(x,y);e.advance(64)
    oldp,oldreach,oldvalues,oldbr=e.inspect()
    oldvalues=[v.clone() for v in oldvalues]
    p,reach=freeze_average(e)
    for a,b in zip(p,oldp):torch.testing.assert_close(a,b,rtol=3e-5,atol=2e-6)
    for a,b in zip(reach,oldreach):torch.testing.assert_close(a,b,rtol=3e-5,atol=2e-6)
    vals=[backup_values(e,p,reach,s)[0] for s in (0,1)]
    for a,b in zip(vals,oldvalues):torch.testing.assert_close(a,b,rtol=3e-5,atol=2e-6)
    # Explicit hand-pair evaluation at an artificial leaf checks orientation,
    # normalization and use of the actual averaged choices (not greedy max).
    leaf=int(e.tree.boundary[0]);last=int(e.tree.lasts[leaf]);cp=e.choice_average()[0]
    payoff=net.call_utility[last]*cp[0,:,None]+(net.call_utility[last]+net.correction[last]).clamp(-1,1)*cp[1,:,None]
    u=payoff*d if actor==0 else -payoff.T*d
    rx,ry=reach[0][:,leaf],reach[1][:,leaf]
    expected=(ry@u.T,-rx@u)
    for s in (0,1):torch.testing.assert_close(vals[s][:,leaf],expected[s],rtol=3e-5,atol=2e-6)
    xx,yy,v,support=normalized_targets(d,rx,ry,*expected)
    joint=(xx@d)*yy;mass=joint.sum(1)
    zero=((v[0]*xx*(yy@d.T)).sum(1)+(v[1]*yy*(xx@d)).sum(1))/mass
    assert float(zero.abs().max())<1e-5
    scores=proposal_scores(e,p,reach,e.tree.boundary)
    assert scores.shape==(3,len(e.tree.boundary)) and np.isfinite(scores).all()
    assert np.min(scores)>=0


def test_no_artificial_value_for_impossible_opponent_support():
    d=torch.tensor([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],dtype=torch.float64)
    x=torch.tensor([[.5,.5,0.]],dtype=torch.float64);y=torch.tensor([[1.,0.,0.]],dtype=torch.float64)
    u=torch.tensor([[.2,.7,.5],[-.4,.3,.6],[.2,.1,-.2]],dtype=torch.float64)*d
    xx,yy,v,s=normalized_targets(d,x,y,y@u.T,-x@u)
    assert torch.equal(s[0],torch.tensor([[True,False,False]]))
    assert torch.equal(v[0],torch.tensor([[.2,0.,0.]],dtype=torch.float64))


def test_selection_unique_stratified_with_zero_deviation_mass():
    ids=np.arange(100);plies=np.repeat([2,3,4,5,6],20)
    scores=np.zeros((3,100));scores[0,0]=1
    chosen,w=select_nodes(ids,plies,scores,80)
    assert len(chosen)==80 and len(set(chosen))==80
    assert {2,3,4,5,6}==set(plies[chosen])
    assert np.isfinite(w).all()


def test_support_weights_and_history_holdout():
    d=torch.ones(3,3,dtype=torch.float64)/9
    rows=[]
    for h in range(1,40):
        rows.append(dict(history=h,last=0,actor=h%2,x=torch.tensor([1.,0.,0.]),
            y=torch.tensor([0.,.5,.5]),v0=torch.zeros(3),v1=torch.zeros(3)))
    data=MatrixData(d,rows)
    torch.testing.assert_close(data.weights.sum(1),torch.ones(39,dtype=d.dtype))
    assert set(data.train.tolist()).isdisjoint(data.valid.tolist())
    # Zero own reach is not impossible counterfactual support.
    assert bool(data.support.all())
    assert bool((data.weights[:,1:3]>0).all())


def test_replay_rejects_invalid_not_small_positive_ranges():
    d=torch.eye(3,dtype=torch.float64)/3
    base=dict(history=3,last=1,actor=0,v0=torch.tensor([.2,.2,.2]),v1=torch.tensor([-.2,-.2,-.2]))
    rows=[dict(base,x=torch.ones(3)*1e-25,y=torch.ones(3)*1e-25),
          dict(base,x=torch.zeros(3),y=torch.ones(3)),
          dict(base,x=torch.tensor([1.,0.,0.]),y=torch.tensor([0.,1.,0.])),
          dict(base,x=torch.ones(3),y=torch.ones(3),v1=torch.ones(3))]
    retained,audit=validated_replay(d,rows)
    assert len(retained)==1
    assert audit['empty_range']==1 and audit['incompatible']==1 and audit['incoherent_target']==1
    torch.testing.assert_close(retained[0]['x'],torch.ones(3)/3)
