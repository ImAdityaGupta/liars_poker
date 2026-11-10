"""Resume only the authorized 2v5 work after the coordinator checkpointed."""
import fcntl,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.showdown_four_meta_core import read_json,write_json

meta=ROOT/'artifacts/showdown_2v5_meta_20261031'
neural=ROOT/'artifacts/showdown_rank6_rotation_20261028'
with (meta/'rotation_owner.lock').open('a') as outer,(neural/'owner.lock').open('a') as inner:
    fcntl.flock(outer,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(inner,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert read_json(neural/'rotation.json')['stage']=='paused'
    assert subprocess.run(['tmux','has-session','-t','=showdown_meta_rotation'],capture_output=True).returncode!=0
    (neural/'PAUSE').touch()  # Do not automatically resume 4v4, even after a meta failure.
    for name in ('PAUSE_ROTATION','META_FAILED','PAUSE'):(meta/name).unlink(missing_ok=True)
    write_json(meta/'rotation.json',dict(stage='starting',allocation='meta',next='meta',meta_only=True,updated_unix=time.time()))
command=f'{sys.executable} -u scripts/run_showdown_meta_rotation.py --neural {neural} --meta {meta} --minutes 1440 --meta-only >> {meta}/outer.log 2>&1'
subprocess.run(['tmux','new-session','-d','-s','showdown_meta_rotation',command],cwd=ROOT,check=True)
print('Meta-only worker started; 4v4 remains checkpointed and parked.')
