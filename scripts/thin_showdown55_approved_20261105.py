"""User-approved 5v5 snapshot thinning; preserve checkpoints and every score."""
import fcntl,json,shutil,sys
from pathlib import Path
ROOT=Path('/root/liars_poker');sys.path.insert(0,str(ROOT))
from scripts.showdown_retention import read,retire
from liars_poker.training.prefix_storage import collect_unused
from liars_poker.eval.neural_snapshot_queue import atomic_json
root=ROOT/'artifacts/showdown_rank6_hybrid34_20261029';run=root/'5v5-hybrid'
with (root/'owner.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert (run/'latest_checkpoint.pt.zst').is_file()
    snapshots=sorted(p for p in (run/'snapshots').iterdir() if p.is_dir() and (p/'READY.json').exists())
    keep={snapshots[0].name,*(p.name for p in snapshots[-2:])}
    keep.update(p.name for p in snapshots if int(p.name.rstrip('i'))%10000==0)
    scores=[read(p) for p in (run/'sampled_evaluation').glob('*/summary.json')]
    for field in ('p_first','p_second','exploitability_estimate'):
        rows=[r for r in scores if field in r and r.get('snapshot') in {p.name for p in snapshots}]
        assert rows,field
        keep.add(min(rows,key=lambda r:r[field])['snapshot'])
    keep.update(read(run/'storage_pins.json').get('snapshots',[]))
    scored={r.get('snapshot') for r in scores}
    keep.update(p.name for p in snapshots if p.name not in scored)
    plan=dict(keep=sorted(keep),remove=[p.name for p in snapshots if p.name not in keep],
              free_before_gib=shutil.disk_usage(root).free/2**30)
    atomic_json(run/'approved_thinning_20261105.json',plan)
    for p in snapshots:
        if p.name not in keep:retire(p,run,'User-approved first/every10k/best/latest2 retention, 5 November')
    collect_unused(run/'.policy_components')
    plan.update(free_after_gib=shutil.disk_usage(root).free/2**30,complete=True)
    atomic_json(run/'approved_thinning_20261105.json',plan)
    print(json.dumps(plan),flush=True)
