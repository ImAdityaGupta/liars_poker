import sqlite3
import numpy as np
import pytest
import torch
from scripts.pbs_handoff_study import HandoffSearch, snapshot_sqlite, statistics,splice_prefix
from scripts.pbs_d1_precision import walk
from scripts.pbs_block_response_service import OpeningBank,BlockPopulation,BlockD1
from tests.test_pbs_block_response_service import small_search


def test_snapshot_is_committed_consistent_and_does_not_modify_source(tmp_path):
    source=tmp_path/'source.sqlite';dest=tmp_path/'copy.sqlite'
    db=sqlite3.connect(source);db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE t(x)');db.execute('INSERT INTO t VALUES(1)');db.commit()
    db.execute('INSERT INTO t VALUES(2)')
    snapshot_sqlite(source,dest)
    with sqlite3.connect(dest) as copied:
        assert copied.execute('SELECT * FROM t').fetchall()==[(1,)]
        copied.execute('INSERT INTO t VALUES(3)')
    assert db.execute('SELECT * FROM t').fetchall()==[(1,),(2,)]
    db.rollback();db.close()


@pytest.mark.parametrize('seat',[0,1])
def test_same_suffix_matches_and_boundary_records_are_not_scorer_joint(seat):
    s=small_search();T=5;bank=OpeningBank.build(s,T,torch.tensor([1,3,5]))
    def attack():
        a=BlockD1(BlockPopulation(s,seat,T,3,seed=6103,opening_bank=bank))
        original=a.choices
        a.choices=lambda hs:np.stack([np.full(3,h.bit_length()+1) if h.bit_count()<4 else original([h])[0] for h in hs])
        return a
    opening=bank.sampled[2].clone();opening.zero_();tree=s.tree(-1,0)
    for node in range(tree.n):
        off=int(tree.offsets[node]);degree=int(tree.degrees[node])
        if degree:
            columns=tree.column[off:off+degree];ix=1 if columns[0]==0 and degree>1 else 0
            opening[off+ix]=1
    observed=[]
    for seed in range(81,101):
        prefix=walk(s,attack(),seat,seed,opening_policy=opening,
            opening_belief=opening,prefix_only=True)
        expected=walk(s,attack(),seat,seed,state=prefix)
        proxy=HandoffSearch(s,s,lambda row:observed.append(row))
        proxy.history=prefix.get('history',0)
        actual=walk(proxy,attack(),seat,seed,state=prefix,log=lambda **kw:proxy.action(kw))
        assert actual['score']==pytest.approx(expected['score'],abs=1e-12)
        assert actual['plies']==expected['plies']
        np.testing.assert_array_equal(actual['controls'],expected['controls'])
    assert observed
    for row in observed:
        assert int(row['history']).bit_count()>=4
        assert int(row['history']).bit_count()%2==0
        assert set(row)=={'history','last','actor','x','y','updates','depth'}


def test_opening_route_and_separate_suffix():
    opening=small_search();suffix=small_search(middle=4)
    proxy=HandoffSearch(opening,suffix)
    assert proxy.tree(-1,0) is opening.tree(-1,0)
    assert proxy.tree(2,0) is suffix.tree(2,0)
    assert proxy.tree(2,0).depth==4


def test_paired_statistics_match_by_seed_not_record_order():
    rows=[dict(variant='HALF2',seat=0,game=7,score=.6,controls=[0.,.1]),
          dict(variant='N006',seat=0,game=2,score=.4,controls=[0.,.0]),
          dict(variant='N006',seat=0,game=7,score=.5,controls=[0.,.1]),
          dict(variant='HALF2',seat=0,game=2,score=.5,controls=[0.,.0])]
    result=statistics(rows)
    assert result['p1']['paired']['HALF2']['gain_pp']==pytest.approx(10.)
    assert result['p1']['individual']['HALF2']['win_percent']==pytest.approx(60.)


def test_common_prefix_changes_only_intended_infosets_in_full_tail():
    from scripts.pbs_call_depth import CallTree
    from scripts.pbs_selective_frontier import SelectiveFrontierTree
    s=small_search();full=CallTree(s.d,s.t,0,0,depth=10)
    shallow=SelectiveFrontierTree(s.d,s.t,0,0,extensions=[3,5])
    same=splice_prefix(full,full.uniform,shallow,shallow.uniform)
    torch.testing.assert_close(same,full.uniform,atol=0,rtol=0)
    call=shallow.uniform.clone();call.zero_()
    for level in shallow.levels[:2]:call[:,level['calls']]=1
    changed=splice_prefix(full,full.uniform,shallow,call)
    edges=torch.cat([z['edges'] for z in full.levels[:2]])
    assert bool((changed[:,edges][:,full.column[edges]==0]==1).all())
    torch.testing.assert_close(changed[:,int(edges[-1])+1:],full.uniform[:,int(edges[-1])+1:],atol=0,rtol=0)
