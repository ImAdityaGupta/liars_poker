from types import SimpleNamespace
import torch
from scripts.showdown_meta_storage import solve_save_budget


def test_atomic_replacement_and_policy_export_budget(tmp_path):
    solver=SimpleNamespace(regret=[torch.zeros(3)],average=[torch.zeros(3)],menu=torch.zeros(5))
    torch.save({'regret':solver.regret,'average':solver.average,'menu':solver.menu},tmp_path/'checkpoint.pt')
    baseline=tmp_path/'baseline';baseline.mkdir()
    (baseline/'hybrid_prefix.pt').write_bytes(b'x'*1000)
    export=tmp_path/'policy_00500'
    budget=solve_save_budget(solver,baseline,export,free_bytes=0)
    # Must fit the entire temporary checkpoint plus policy, not merely their
    # growth relative to the previous checkpoint, which still exists.
    assert budget['required_bytes'] > (tmp_path/'checkpoint.pt').stat().st_size+1000+8*2**30
    assert not budget['ok']
    assert not solve_save_budget(solver,baseline,export,free_bytes=budget['required_bytes']-1)['ok']
    assert solve_save_budget(solver,baseline,export,free_bytes=budget['required_bytes'])['ok']
    export.mkdir();(export/'READY.json').write_text('{}')
    assert solve_save_budget(solver,baseline,export,free_bytes=0)['required_bytes']==budget['required_bytes']-1000
