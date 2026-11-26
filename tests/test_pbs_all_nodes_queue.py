import json
import sys
from types import SimpleNamespace
import pytest


@pytest.mark.parametrize('diagnostic_returncode',[0,1])
def test_followup_precedes_training_even_on_diagnostic_failure(tmp_path,monkeypatch,diagnostic_returncode):
    from scripts import launch_pbs_depth_learning as launch
    train=tmp_path/'train';train.mkdir();out=tmp_path/'diagnostic'
    token=train/'queued_all_nodes_evaluation.json'
    token.write_text(json.dumps(dict(kind='all_nodes_budget_evaluation',after='frozen',out=str(out))))
    calls=[]
    def run(cmd,**kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=diagnostic_returncode if 'scripts/run_pbs_all_nodes_budget_eval.py' in cmd else 0)
    monkeypatch.setattr(launch.subprocess,'run',run)
    monkeypatch.setattr(sys,'argv',['launch','--out',str(train),'--arm','A','--opponent','fixed','--coefficients','coefficients'])
    launch.main()
    assert len(calls)==2
    assert calls[0][2]=='scripts/run_pbs_all_nodes_budget_eval.py'
    assert 'scripts/run_pbs_depth_learning.py' in calls[1]
    assert not token.exists()
    assert json.loads((out/'queue_exit.json').read_text())['returncode']==diagnostic_returncode


def test_every_local_budget_is_4096():
    from scripts.pbs18_core import game18
    from scripts.pbs_fixed_seat import SeatValue
    from scripts.pbs_broad_avg import BroadSearch
    from scripts.run_pbs_all_nodes_budget_eval import assert_all_budgets
    d,t,c=game18();net=SeatValue(d,t,c,width=32).eval()
    search=BroadSearch(d,t,net,opening_updates=4096,deep_updates=4096,deep_graph=False)
    assert_all_budgets(search)
    search.deep_updates=512
    with pytest.raises(AssertionError,match='Unexpected search cap'):assert_all_budgets(search)
