import copy
import pytest
from scripts.run_pbs55_feature_learning import config_changes,final_label,training_deadline


def test_only_budget_extension_is_allowed():
    old={'hours':6,'seed':7,'phase2':{'from_round':2}}
    new={**old,'hours':12}
    assert config_changes(old,new)=={'hours':{'from':6,'to':12}}
    assert old['hours']==6
    assert config_changes(new,new)=={}
    for bad in ({**new,'seed':8},{**old,'hours':3},{**old,'hours':float('inf')}):
        with pytest.raises(ValueError):config_changes(old,bad)


def test_pilot_phase_migration_still_allowed():
    old={'hours':6,'seed':7}
    new={**old,'phase2':{'from_round':2}}
    assert config_changes(old,new)=={'phase2':{'from_round':2}}


def test_completed_run_needs_larger_budget_and_keeps_final_evaluations():
    elapsed=22266.83
    assert elapsed>=training_deadline(6)
    assert elapsed<training_deadline(12)
    evaluations=[{'label':'final','round':14}]
    prior=copy.deepcopy(evaluations)
    assert final_label([],14)=='final'
    assert final_label(evaluations,14)=='final'
    assert final_label(evaluations,28)=='final_r0028'
    evaluations.append({'label':'final_r0028','round':28})
    assert final_label(evaluations,28)=='final_r0028'
    assert evaluations[:1]==prior
