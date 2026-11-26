"""Check unattended boundary handoff without starting CUDA or a real child."""
import json
from types import SimpleNamespace
import pytest
from scripts import queue_pbs_matrix_games48 as queue


def fixture_run(tmp_path, monkeypatch, *, indefinite, final=10, evaluated=True):
    out=tmp_path/'run';out.mkdir()
    state=dict(state='prepared',old_pid=11,games=48,indefinite=indefinite,
               final_learning_cycle=None if indefinite else final)
    def save(name,data): (out/name).write_text(json.dumps(data))
    save('collection_transition.json',state)
    save('worker.json',dict(pid=11,final_learning_cycle=final,source_sha256={},first_learning_cycle=4))
    save('recipe.json',dict(games=48,cycles=2))
    save('status.json',dict(stage='complete'))
    rows=[dict(stage='cycle_complete',cycle=7)]
    if evaluated:rows.append(dict(stage='evaluation_complete',round=7,opponent='D1'))
    (out/'events.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    (out/'checkpoint.pt').write_bytes(b'checkpoint existence fixture')
    (out/'STOP_AFTER_CYCLE').write_text('stop')
    monkeypatch.setattr(queue,'OUT',out);monkeypatch.setattr(queue,'STATE',out/'collection_transition.json')
    monkeypatch.setattr(queue,'running',lambda pid,needle:pid==22)
    monkeypatch.setattr(queue.time,'sleep',lambda _:None)
    commands=[]
    def start(args,**kwargs):
        commands.append(args)
        save('recipe.json',dict(games=int(args[args.index('--games')+1]),cycles=int(args[args.index('--cycles')+1])))
        return SimpleNamespace(pid=22)
    monkeypatch.setattr(queue.subprocess,'Popen',start)
    return out,commands


@pytest.mark.parametrize('indefinite,expected',[(False,2),(True,0)])
def test_boundary_handoff(tmp_path,monkeypatch,indefinite,expected):
    out,commands=fixture_run(tmp_path,monkeypatch,indefinite=indefinite)
    queue.run()
    assert len(commands)==1
    args=commands[0]
    assert args[args.index('--cycles')+1]==str(expected)
    assert '--resume' in args and args[args.index('--games')+1]=='48'
    assert (out/'checkpoint.pt').read_bytes()==b'checkpoint existence fixture'
    assert not (out/'STOP_AFTER_CYCLE').exists()
    receipt=json.loads((out/'collection_transition.json').read_text())
    assert receipt['startup_verified'] and receipt['first_learning_cycle']==9
    assert receipt['remaining_cycles']==(None if indefinite else 2)


def test_unfinished_evaluation_cannot_advance(tmp_path,monkeypatch):
    out,commands=fixture_run(tmp_path,monkeypatch,indefinite=True,evaluated=False)
    with pytest.raises(AssertionError):queue.run()
    assert not commands and (out/'STOP_AFTER_CYCLE').exists()


def test_completed_finite_run_stops(tmp_path,monkeypatch):
    out,commands=fixture_run(tmp_path,monkeypatch,indefinite=False,final=8)
    queue.run()
    assert not commands
    assert json.loads((out/'collection_transition.json').read_text())['state']=='complete'
