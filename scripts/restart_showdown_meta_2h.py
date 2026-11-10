"""Recover the initial missing-dependency launch and set two-hour visits."""
import fcntl,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.showdown_four_meta_core import read_json,write_json

meta=ROOT/'artifacts/showdown_2v5_meta_20261031'
neural=ROOT/'artifacts/showdown_rank6_rotation_20261028'
if '--pause' in sys.argv:
    (meta/'PAUSE_ROTATION').touch()
    print('Requested clean scheduler pause.')
else:
    import zstandard
    assert zstandard.ZstdDecompressor().decompress(zstandard.ZstdCompressor(write_checksum=True).compress(b'verified'))==b'verified'
    with (meta/'rotation_owner.lock').open('a') as outer, (neural/'owner.lock').open('a') as inner:
        fcntl.flock(outer,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(inner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert read_json(neural/'rotation.json')['stage']=='paused'
        assert subprocess.run(['tmux','has-session','-t','=showdown_meta_rotation'],capture_output=True).returncode!=0
        old=read_json(neural/'rotation.json');write_json(meta/'rotation_before_two_hours.json',old)
        old['stage']='visit_complete';write_json(neural/'rotation.json',old)
        for name in ('PAUSE_ROTATION','META_FAILED','PAUSE'):(meta/name).unlink(missing_ok=True)
        write_json(meta/'rotation.json',dict(stage='launching',next='meta',minutes=120,updated_unix=time.time()))
        write_json(meta/'status.json',dict(stage='starting',meta_started=True,updated_unix=time.time()))
    subprocess.run(['tmux','kill-session','-t','=showdown_meta_monitor'],check=True)
    monitor=[sys.executable,'-u','scripts/monitor_showdown_four_meta.py','--root',str(meta),'--port','18807']
    subprocess.run(['tmux','new-session','-d','-s','showdown_meta_monitor',*monitor],cwd=ROOT,check=True)
    command=f'{sys.executable} -u scripts/run_showdown_meta_rotation.py --neural {neural} --meta {meta} --minutes 120 >> {meta}/outer.log 2>&1'
    subprocess.run(['tmux','new-session','-d','-s','showdown_meta_rotation',command],cwd=ROOT,check=True)
    print('Compression checked; 120-minute rotation launched.')
