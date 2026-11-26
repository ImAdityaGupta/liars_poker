"""Live study scores must survive study switches and incomplete seat panels."""
import json
import pytest
from scripts import monitor_pbs_sog_matrix as monitor


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def matchlog(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r)+'\n' for r in values))


def test_live_seat_visible_before_result_file_and_history_retained(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, 'LAB', tmp_path)
    old = tmp_path/'opening_idea_study_20261122'/'projected256k'
    completed = dict(scores={s: dict(n=256, win_percent=49., ci95=[48., 50.]) for s in ('P1','P2')}, gap=2.)
    write(old/'result.json', completed)
    new = tmp_path/'last_claim_leaf_20261123'
    matchlog(new/'nov10_exact'/'matches.jsonl', [dict(seat=0, index=i, controlled=v) for i,v in enumerate([.4,.5,.6])])
    write(new/'status.json', dict(stage='evaluation', candidate='nov10_exact', requested=128))
    active=dict(phase='studies', study=new.name)
    results=monitor.diagnostic_results(active)
    assert {r['name'] for r in results}=={'nov10_exact','projected256k'}
    r=next(r for r in results if r['name']=='nov10_exact')
    assert r['scores']['P1']['n']==3 and r['scores']['P1']['win_percent']==pytest.approx(50.)
    assert r['scores']['P2'] is None and r['gap'] is None and r['gap_ci'] is None
    assert r['provisional'] and r['running']
    # Include an in-progress final line: completed rows still render.
    with (new/'nov10_exact'/'matches.jsonl').open('a') as f:
        f.write(json.dumps(dict(seat=1,index=0,controlled=.55))+'\n{"seat":')
    r=next(r for r in monitor.diagnostic_results(active) if r['name']=='nov10_exact')
    assert r['scores']['P2']['n']==1 and r['gap']==pytest.approx(-5.)
    assert r['gap_ci'] is None
    # Switching back must retain the November 10 row too.
    assert len(monitor.diagnostic_results(dict(phase='studies',study=old.parent.name)))==2


def test_precision_extension_uses_appended_scores_not_stale_final(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, 'LAB', tmp_path)
    directory=tmp_path/'opening_idea_study_20261122'
    path=directory/'projected64k'
    write(path/'result.json',dict(scores={s:dict(n=2,win_percent=40.,ci95=[30.,50.]) for s in ('P1','P2')},gap=20.))
    matchlog(path/'matches.jsonl',[dict(seat=s,index=i,controlled=v) for s in (0,1) for i,v in enumerate([.4,.5,.6])])
    active=dict(phase='studies',study=directory.name)
    r=monitor.diagnostic_results(active)[0]
    assert r['provisional'] and r['gap']==pytest.approx(0.)
    assert r['scores']['P1']['n']==3 and r['gap_ci'][0]<0<r['gap_ci'][1]
    assert r['last_completed']['scores']['P1']['n']==2
    write(path/'result.json',dict(scores=r['scores'],gap=r['gap'],gap_ci=r['gap_ci']))
    assert not monitor.diagnostic_results(active)[0]['provisional']


def test_block_matchups_are_not_reported_as_exploitability(tmp_path,monkeypatch):
    monkeypatch.setattr(monitor,'LAB',tmp_path)
    path=tmp_path/'matrix_blocks_20261123'/'block_M_H152'
    matchlog(path/'matches.jsonl',[dict(seat=0,index=0,controlled=.52)])
    assert monitor.diagnostic_results(dict(study=path.parent.name))==[]
    result=monitor.block_results()
    assert result['scores']['P1']['win_percent']==52
    assert result['scores']['P2'] is None
    assert 'gap' not in result
    # Fast-finishing trajectories must not bias the provisional panel.
    matchlog(path/'matches.jsonl',[dict(seat=0,index=0,controlled=.52),dict(seat=0,index=2,controlled=1.)])
    assert monitor.block_results()['scores']['P1']['n']==1


def test_new_block_d1_is_separate_and_smoke_is_hidden(tmp_path,monkeypatch):
    monkeypatch.setattr(monitor,'LAB',tmp_path)
    (tmp_path/'matrix_blocks_20261123').mkdir()
    study=tmp_path/'matrix_block_d1_20261124'
    result=dict(scores={s:dict(n=3,win_percent=48.,ci95=[47.,49.]) for s in ('P1','P2')},gap=4.)
    write(study/'block_M_ownD1'/'result.json',result)
    write(study/'smoke'/'result.json',result)
    rows=monitor.diagnostic_results(dict(phase='studies',study=study.name))
    assert [r['name'] for r in rows]==['block_M_ownD1']
    assert rows[0]['gap']==4.
    assert monitor.block_results()['own_d1']['result']['gap']==4.
