"""Regression for tmux prefix matching that stranded both evaluated learners."""
import json
from types import SimpleNamespace
import pytest
from scripts import queue_pbs_pairwise_matrix as queue


def test_dashboard_session_does_not_block_training_resume(tmp_path,monkeypatch):
    training=tmp_path/'training';training.mkdir()
    out=tmp_path/'evaluation';out.mkdir()
    calls=[]
    def run(cmd,**kw):
        calls.append(cmd)
        if cmd[1]=='has-session':
            # Only pbs_strong_A_dashboard exists. Prefix lookup reports true.
            return SimpleNamespace(returncode=1 if cmd[-1]=='=pbs_strong_A' else 0)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(queue.subprocess,'run',run)
    monkeypatch.setattr(queue.time,'sleep',lambda _:pytest.fail('Dashboard mistaken for learner'))
    queue.resume_training('A',out,training,0,None)
    assert sum(c[1]=='new-session' for c in calls)==1
    state=json.loads((out/'supervisor.json').read_text())
    assert state['kind']=='training_resumed' and state['complete']


def test_resume_failure_remains_visible(tmp_path,monkeypatch):
    out=tmp_path/'evaluation';out.mkdir()
    monkeypatch.setattr(queue,'session_exists',lambda _:False)
    def fail(*a,**kw):raise RuntimeError('tmux launch failed')
    monkeypatch.setattr(queue.subprocess,'run',fail)
    with pytest.raises(RuntimeError,match='tmux launch failed'):
        queue.resume_training('B',out,tmp_path/'training',0,None)
    state=json.loads((out/'supervisor.json').read_text())
    assert state['kind']=='resume_failed'
    assert 'tmux launch failed' in state['resume_error']
