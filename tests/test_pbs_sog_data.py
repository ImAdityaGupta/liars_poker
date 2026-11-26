import torch
from collections import Counter
from scripts.pbs_sog_data import CandidatePool,input_key,band,capture_frontier
from scripts.pbs_sog import SOGSearch
from scripts.pbs_sog_v2_search import CapturingSearch

def row(i,last=20,actor=0,ply=4,generation=0):
    x=torch.tensor([i+1.,1.,2.]);x/=x.sum();y=torch.tensor([.2,.3,.5])
    return dict(last=last,actor=actor,x=x,y=y,ply=ply,generation=generation,
                history=(1<<last)|1,source='frontier',key=str((i,last,actor)))

def test_dedup_before_solve_and_distinguish_both_factors():
    a=row(0);a['key']=input_key(a);b=dict(a,y=torch.tensor([.3,.2,.5]));b['key']=input_key(b)
    p=CandidatePool([a,a,b]);assert len(p.rows)==2 and p.duplicates==1
    assert a['key']!=b['key']

def test_population_scheduler_ages_small_groups_and_caps_terminal():
    p=CandidatePool([row(i) for i in range(64)]+[row(100,last=4)]+[row(i,last=65) for i in range(64)])
    kw=dict(batch=64,min_batch=16,remaining=128,round_id=0,used=Counter(),terminal_used=0,terminal_cap=0)
    a,terminal=p.choose(**kw);assert len(a)==64 and not terminal;p.commit(a)
    assert not p.choose(**kw)[0]
    kw['round_id']=2;a,_=p.choose(**kw);assert len(a)==1 and a[0]['last']==4

def test_excluded_and_bounded_pool():
    rows=[row(i,ply=2+i%10) for i in range(150)]
    p=CandidatePool(capacity=90);p.add(rows,excluded={rows[0]['key']})
    assert len(p.rows)==90 and rows[0]['key'] not in p.rows
    assert set(band(r) for r in p.rows.values())=={'early','middle','late'}

def test_frontier_capture_unique_actual_ranges_and_history():
    torch.set_num_threads(1);torch.manual_seed(13)
    d=torch.ones(3,3,dtype=torch.float64);t=torch.rand(3,3,8,dtype=torch.float64)>.5;t=t.double()
    x=torch.full((2,3),1/3,dtype=torch.float64)
    q=SOGSearch(d,t,net=None,passes=0,updates=8,terminal_cutoff=0,graph=False).solve(3,x,x)
    roots=[dict(history=3),dict(history=3)]
    rows=capture_frontier(q,10000,0,roots=roots)
    assert len(rows)<=2*len(q.e.tree.boundary)
    assert all(r['history']&3==3 and r['ply']==4 and r['actor']==0 for r in rows)
    assert all(torch.isclose(r['x'].sum(),torch.tensor(1.,dtype=torch.float64)) for r in rows)
    p=CandidatePool(rows);assert len(p.rows)<=len(rows)

def test_capture_does_not_change_solve():
    torch.manual_seed(13);torch.set_num_threads(1)
    d=torch.ones(3,3,dtype=torch.float64);t=(torch.rand(3,3,8,dtype=torch.float64)>.5).double()
    x=torch.tensor([[.2,.3,.5]],dtype=torch.float64);y=x.flip(-1).clone();seen=[]
    kw=dict(passes=1,selection_updates=4,extra_edges=30,updates=40,terminal_cutoff=0,graph=False)
    ref=SOGSearch(d,t,**kw).solve(3,x,y)
    new=CapturingSearch(d,t,**kw,on_iterate=lambda q,i:seen.extend(capture_frontier(q,4,0,sample_id=i))).solve(3,x,y)
    assert seen
    for seat in (0,1):
        torch.testing.assert_close(ref.p[seat],new.p[seat],rtol=0,atol=0)
        torch.testing.assert_close(ref.labels()[seat],new.labels()[seat],rtol=0,atol=0)


def test_public_history_split_keeps_iterate_variants_together():
    from scripts.run_pbs_sog_v2 import split_key
    a=dict(row(1),history=19);b=dict(row(2),history=19)
    assert input_key(a)!=input_key(b)
    assert split_key(a)==split_key(b)


def test_batched_capture_preserves_original_ancestry():
    torch.set_num_threads(1)
    d=torch.ones(3,3,dtype=torch.float64);t=(torch.rand(3,3,8)>.5).double()
    x=torch.full((2,3),1/3,dtype=torch.float64)
    q=SOGSearch(d,t,net=None,passes=0,updates=4,terminal_cutoff=0,graph=False).solve(17,x,x)
    rows=capture_frontier(q,1000,0,roots=[dict(history=17),dict(history=30)])
    assert {r['origin'] for r in rows}=={'17','30'}
    assert all(r['history']&int(r['origin'])==int(r['origin']) for r in rows)
    assert all(r['ply']==int(r['origin']).bit_count()+2 for r in rows)
