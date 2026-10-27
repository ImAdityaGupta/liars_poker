"""Check historical/future snapshot routing and schedule validation without GPU work."""
import json,sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cfr69_mu_schedule import solve_plan,final_snapshot
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    assert solve_plan(root,7)['updates']==2000
    override=dict(from_meta=8,updates=4000,microbatch_schedule='2x1000,3x3000')
    (root/'solve_schedule.json').write_text(json.dumps(override))
    assert final_snapshot(root,7).name=='snapshot_02000'
    assert final_snapshot(root,8).name=='snapshot_04000'
    assert solve_plan(root,99)['updates']==4000
    assert sum(n*k for n,k in [tuple(map(int,s.split('x'))) for s in solve_plan(root,8)['microbatch_schedule'].split(',')])*32768==360448000
    override['updates']=3000;(root/'solve_schedule.json').write_text(json.dumps(override))
    try:solve_plan(root,8)
    except ValueError:pass
    else:raise AssertionError('Invalid schedule accepted')
print('Historical 2k routing, future 4k routing, 360,448,000 roots/player and invalid schedule rejection passed.')
