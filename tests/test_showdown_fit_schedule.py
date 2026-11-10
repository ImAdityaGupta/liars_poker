import json
import pytest
from scripts.showdown_fit_schedule import prepare,permitted_resume_changes,FIT_KEYS

OLD=dict(regret_fixed_lr=.001,regret_train_steps=24,strategy_train_steps=6,spec={'hand_size':2})
NEW=dict(regret_fixed_lr=.0003,regret_train_steps=120,strategy_train_steps=30)

def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data))

def setup(tmp_path,gate=None):
    run=tmp_path/'2v4';run.mkdir()
    write(run/'next_visit_fit_recipe.json',dict(settings=NEW,first_visit=15,**({'gate':gate} if gate else {})))
    return run

def test_next_cycle_only_and_persistent(tmp_path):
    run=setup(tmp_path)
    write(tmp_path/'rotation.json',{'visit':14})
    assert prepare(run,OLD)==OLD
    write(tmp_path/'rotation.json',{'visit':17})
    new=prepare(run,OLD)
    assert new=={**OLD,**NEW}
    assert permitted_resume_changes(run,new)==FIT_KEYS
    assert prepare(run,OLD)==new  # Old queue config on a subsequent visit cannot revert it.
    with pytest.raises(ValueError):permitted_resume_changes(run,OLD)

def test_gate_waits_and_retains_improvement_then_changes_when_flat(tmp_path):
    run=setup(tmp_path,dict(first_4m_publication=7500,baseline_p2_win=.35665,margin=.001))
    write(tmp_path/'rotation.json',{'visit':18})
    def score(i,p):write(run/f'sampled_evaluation/{i}/summary.json',dict(iteration=i,p_first=1-p))
    score(7000,.35665);score(7500,.36)
    assert prepare(run,OLD)==OLD
    score(8000,.36)
    assert prepare(run,OLD)==OLD
    score(8500,.354);score(9000,.355)
    assert prepare(run,OLD)=={**OLD,**NEW}

def test_no_implicit_permission_and_no_architecture_changes(tmp_path):
    run=tmp_path/'run';run.mkdir()
    assert permitted_resume_changes(run,OLD)==set()
    assert prepare(run,OLD)==OLD
    write(run/'next_visit_fit_recipe.json',dict(first_visit=0,settings={**NEW,'hidden_size':1}))
    with pytest.raises(ValueError):prepare(run,OLD)
