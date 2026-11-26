import copy
from types import SimpleNamespace
import torch
from scripts import pbs_dense_collection as dense


def labels(n=32,start=1):
    h=torch.arange(start,start+n)
    return dict(last=torch.full((n,),20),actor=torch.zeros(n,dtype=torch.long),
        x=torch.full((n,3),1/3),y=torch.full((n,3),1/3),v0=torch.zeros(n,3),v1=torch.zeros(n,3),
        count=torch.ones(n),history_lo=h,history_hi=torch.zeros_like(h),
        teacher_updates=torch.full((n,),16),refined=torch.zeros(n,dtype=torch.bool))


def test_replay_retains_whole_history_folds_and_resumes_identically():
    a=dense.OrdinaryReplay(40,10);a.add(labels(),1)
    b=dense.OrdinaryReplay(40,999);b.load_state_dict(copy.deepcopy(a.state_dict()))
    for replay in (a,b):replay.add(labels(32,17),2)
    assert len(a.data['last'])==40
    for k in a.data:torch.testing.assert_close(a.data[k],b.data[k])
    for h in a.data['history_lo'].unique():
        fold=a.data['validation'][a.data['history_lo']==h]
        assert bool((fold==fold[0]).all())
    assert int((a.data['birth']==2).sum())>=20
    assert bool((a.weights()==1).all())


class FakeSearch:
    d=torch.ones(3,3);t=torch.ones(3,3,69)
    def batch(self,*args):return 4
    def budget(self,last,updates):return updates
    def clear(self):pass
    def set_histories(self,hs):pass
    def tree(self,last,actor):return SimpleNamespace(last=last,actor=actor)
    def solve(self,last,actor,x,y,count,draws=None,values=True):
        return dict(values=(torch.full_like(x,count/1000),torch.full_like(y,-count/1000)),
                    sampled_policy=None,belief_policy=None)


def test_refinement_replaces_same_rows_and_group_resume_preserves_results(monkeypatch):
    def no_children(*args,**kwargs):
        return dict(last=torch.zeros(0,dtype=torch.long),actor=torch.zeros(0,dtype=torch.long),
                    x=torch.empty(0,3),y=torch.empty(0,3),history_lo=torch.zeros(0,dtype=torch.long),
                    history_hi=torch.zeros(0,dtype=torch.long),fallbacks=0,impossible_joint=0)
    monkeypatch.setattr(dense,'advance',no_children)
    initial=dense.new_collection(91);initial['stage']='groups'
    for last in (15,20):
        d=labels(20,last*100)
        initial['pending'][(last,0)]=[{k:d[k] for k in ('x','y','history_lo','history_hi')}]
    full=[];resumed=[];checkpoints=[]
    args=dict(episodes=20,updates=16,opening_updates=512,refine_fraction=.5,refine_updates=512,log=lambda **kw:None)
    state=copy.deepcopy(initial);torch.manual_seed(111)
    assert dense.collect_large(FakeSearch(),state,on_group=full.append,checkpoint=lambda:None,**args)
    state=copy.deepcopy(initial);torch.manual_seed(111)
    assert not dense.collect_large(FakeSearch(),state,on_group=resumed.append,
        checkpoint=lambda:checkpoints.append((copy.deepcopy(state),torch.get_rng_state())),
        should_pause=lambda:len(resumed)==1,**args)
    state,rng=checkpoints[-1];torch.set_rng_state(rng)
    assert dense.collect_large(FakeSearch(),state,on_group=resumed.append,checkpoint=lambda:None,**args)
    assert sum(len(x['last']) for x in resumed)==40
    for f,r in zip(full,resumed):
        for k in f:torch.testing.assert_close(f[k],r[k])
        assert r['refined'].any() and (~r['refined']).any()
        torch.testing.assert_close(r['v0'][:,0],r['teacher_updates'].float()/1000)
        assert len(r['history_lo'].unique())==len(r['last'])
    assert state['stage']=='complete'


def test_training_and_eval_budgets_do_not_leak():
    search=object.__new__(dense.DenseDataSearch)
    search.opening_updates=512;search.terminal_updates=128;search.terminal=lambda last:last>=56
    assert search.budget(-1,16)==512
    assert search.budget(20,16)==16
    assert search.budget(60,16)==128
    assert search.budget(60,512)==512
