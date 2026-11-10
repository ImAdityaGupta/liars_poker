"""Apply the user-approved 1 Nov manifest and resume only the 5v3/3v5 queue."""
import fcntl,json,shutil,subprocess,sys,time
from pathlib import Path
REPO=Path('/root/liars_poker')
ROOT=(REPO/'artifacts/showdown_rank6_hybrid34_20261029').resolve()
manifest=REPO/'artifacts/showdown_35_cleanup_approved_20261101.json'
plan=json.loads(manifest.read_text(encoding='utf-8-sig'))
with (ROOT/'owner.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert subprocess.run(['tmux','has-session','-t','=showdown_hybrid34'],capture_output=True).returncode!=0
    for group,count in zip(plan,(39,43)):
        assert group['game'] in ('5v3-hybrid','3v5-hybrid') and len(group['remove'])==count
        run=ROOT/group['game'];snapshots=(run/'snapshots').resolve()
        assert (run/'latest_checkpoint.pt.zst').exists()
        for name in group['keep']:assert (snapshots/name/'READY.json').exists()
        for item in group['remove']:
            path=Path(item['path']).resolve()
            assert path.parent==snapshots and path.name not in group['keep']
            assert path.is_dir() and (path/'READY.json').exists()
            item['ready_metadata']=json.loads((path/'READY.json').read_text())
    # Persist the approved exact paths and original metadata before deletion.
    record=ROOT/'snapshot_cleanup_20261101.json'
    record.write_text(json.dumps(dict(plan=plan,approved=True,started=time.time()),indent=2))
    for group in plan:
        for item in group['remove']:shutil.rmtree(Path(item['path']))
    free=shutil.disk_usage(ROOT).free
    record.write_text(json.dumps(dict(plan=plan,approved=True,completed=time.time(),free_bytes=free),indent=2))
    (ROOT/'PAUSE').unlink(missing_ok=True)
command=f'{sys.executable} -u scripts/run_showdown_rotation.py --root {ROOT} --visit-minutes 60 >> {ROOT}/rotation.log 2>&1'
subprocess.run(['tmux','new-session','-d','-s','showdown_hybrid34',command],cwd=REPO,check=True)
print(json.dumps(dict(free_gib=free/2**30,resumed=True)))
