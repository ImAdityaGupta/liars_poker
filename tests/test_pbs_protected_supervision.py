import torch
from scripts.pbs18_core import game18
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_selective_search import ForestTree
from scripts.pbs_protected_supervision import ProtectedCapture,ProtectedReplay,histories,summary,public_validation


@torch.no_grad()
def test_capture_preserves_search_and_provenance():
    torch.set_num_threads(1);torch.manual_seed(244)
    d,t,c=game18();net=SeatValue(d,t,c,width=16).eval()
    for actor,hs in ((0,[3,5]),(1,[7,11])):
        last=max(h.bit_length()-1 for h in hs)
        # Same public last, distinct earlier histories, correct actor parity.
        hs=([5,6] if actor==0 else [11,13]);last=max(hs).bit_length()-1
        tree=ForestTree(d,t,last,actor,hs,[set(),set()])
        x=torch.rand(1,2,len(d));y=torch.rand_like(x);x/=x.sum(-1,keepdim=True);y/=y.sum(-1,keepdim=True)
        cap=ProtectedCapture('cpu',12,capacity=800,captures=2);cap.set_context(hs,8)
        engine=BroadAvgEngine(tree,net,1,graph=False)
        state=torch.random.get_rng_state().clone()
        before=engine.run(x,y,8,draws=torch.full((1,2),8))
        after=engine.run(x,y,8,draws=torch.full((1,2),8),capture=cap)
        assert torch.equal(state,torch.random.get_rng_state())
        for key in ('sampled_policy','belief_policy'):
            torch.testing.assert_close(before[key],after[key],rtol=0,atol=0)
        for a,b in zip(before['values'],after['values']):torch.testing.assert_close(a,b,rtol=0,atol=0)
        q=cap.finish();assert len(q['last'])>0
        assert set(q['query_phase'].tolist())=={0,1}
        assert bool((q['source_updates']==8).all())
        assert bool((q['capture_iteration']>=1).all()&(q['capture_iteration']<=8).all())
        for i,h in enumerate(histories(q)):
            src=int(q['source_history_lo'][i])|(int(q['source_history_hi'][i])<<62)
            assert src in hs and h&src==src
            assert h.bit_length()-1==q['last'][i] and h.bit_count()%2==q['actor'][i]
            assert q['query_ply'][i]==h.bit_count() and q['source_ply'][i]==src.bit_count()


def fake_rows(n,s=0,kind=0):
    h=torch.arange(n)%50+1
    d=dict(last=h.clone(),actor=h%2,x=torch.full((n,2),.5),y=torch.full((n,2),.5),
           v0=torch.zeros(n,2),v1=torch.zeros(n,2),count=torch.ones(n),
           history_lo=h,history_hi=torch.zeros(n,dtype=torch.long))
    from scripts.pbs_protected_supervision import META
    for k in META:
        if k not in d:d[k]=torch.zeros(n,dtype=torch.long)
    d['stratum'].fill_(s);d['source_ply'].fill_(0 if s==0 else 2 if s==1 else 6)
    d['query_kind'].fill_(kind)
    return d


def test_late_flood_cannot_evict_early_and_replay_weights_resume():
    cap=ProtectedCapture('cpu',9,capacity=100)
    for s in range(3):
        for kind in (0,1):cap.record(fake_rows(1000,s,kind))
    q=cap.finish();assert summary(q)['stratum']=={0:50,1:30,2:20}
    for kind in (0,1):assert int((q['query_kind']==kind).sum())==50
    replay=ProtectedReplay(200)
    replay.add(fake_rows(100),1,0);replay.add(q,1,1)
    for s in (1,2):replay.add(fake_rows(1000,s),2,1)
    assert int(((replay.data['source']==1)&(replay.data['stratum']==0)).sum())==50
    w=replay.weights();assert bool(torch.isfinite(w).all())
    for fold in (False,True):
        m=replay.data['validation']==fold
        if bool(m.any()):
            torch.testing.assert_close(w[m].sum(),torch.tensor(1.))
            for src in (0,1):torch.testing.assert_close(w[m&(replay.data['source']==src)].sum(),torch.tensor(.5))
    restored=ProtectedReplay(200);restored.load_state_dict(replay.state_dict())
    torch.testing.assert_close(restored.weights(),w,rtol=0,atol=0)
    replay.add(q,3,1);restored.add(q,3,1)
    for k,v in replay.data.items():torch.testing.assert_close(v,restored.data[k],rtol=0,atol=0)


def test_public_history_holdout_does_not_leak_nearby_beliefs():
    d=fake_rows(200);mask=public_validation(d)
    d['x']=torch.rand_like(d['x']);d['query_phase'].fill_(1)
    assert torch.equal(mask,public_validation(d))


@torch.no_grad()
def test_terminal_teacher_never_queries_network_and_reports_gap():
    from types import SimpleNamespace
    from scripts.pbs_protected_supervision import QueryTeacher,META
    d,t,_=game18()
    def forbidden(*args,**kwargs):raise AssertionError('Terminal teacher touched neural search')
    search=SimpleNamespace(d=d,t=t,net=forbidden,clear=lambda:None,solve=forbidden)
    teacher=QueryTeacher(search,terminal_updates=128)
    for actor,hist in ((0,(1<<12)|(1<<15)),(1,1<<15)):
        data=fake_rows(2);data['x']=torch.ones(2,len(d))/len(d);data['y']=data['x'].clone()
        data['last'].fill_(15);data['actor'].fill_(actor);data['history_lo'].fill_(hist)
        got,_=teacher.solve(data,torch.arange(2))
        assert bool((got['teacher_kind']==0).all())
        assert bool(torch.isfinite(got['terminal_gap_percent']).all())
        assert float(got['terminal_gap_percent'].max())<1.
        for k in META:assert torch.equal(got[k],data[k])
