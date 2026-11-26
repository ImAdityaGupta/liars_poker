from types import SimpleNamespace
import pytest
from scripts import queue_pbs_repair_overnight as queue


@pytest.mark.parametrize('codes,succeeds',[([-11,0],True),([-6,0],True),([-11,-11],False),([1],False)])
def test_native_recovery_is_bounded_and_python_errors_are_not_retried(tmp_path,monkeypatch,codes,succeeds):
    monkeypatch.setattr(queue,'OUT',tmp_path)
    events=[];calls=[];pending=iter(codes)
    monkeypatch.setattr(queue,'note',lambda **v:events.append(v))
    monkeypatch.setattr(queue,'append_report',lambda label:None)
    def popen(command,**kw):
        calls.append((command,kw));code=next(pending)
        return SimpleNamespace(pid=123,returncode=code,poll=lambda:code)
    monkeypatch.setattr(queue.subprocess,'Popen',popen)
    if succeeds:queue.child(['worker.py'],'candidate16')
    else:
        with pytest.raises(RuntimeError):queue.child(['worker.py'],'candidate16')
    assert len(calls)==len(codes)
    assert all(kw['env']['PYTHONFAULTHANDLER']=='1' for _,kw in calls)
    assert all(command==calls[0][0] for command,_ in calls)
    assert sum(e['stage']=='native_restart' for e in events)==int(len(codes)>1)


def test_pause_prevents_native_restart(tmp_path,monkeypatch):
    monkeypatch.setattr(queue,'OUT',tmp_path)
    monkeypatch.setattr(queue,'note',lambda **v:None)
    calls=[]
    def popen(*args,**kw):
        calls.append(1);(tmp_path/'PAUSE').write_text('operator request')
        return SimpleNamespace(pid=123,returncode=-11,poll=lambda:-11)
    monkeypatch.setattr(queue.subprocess,'Popen',popen)
    with pytest.raises(RuntimeError,match='PAUSE'):queue.child(['worker.py'],'candidate16')
    assert len(calls)==1
