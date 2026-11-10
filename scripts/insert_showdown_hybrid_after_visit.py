"""Wait for the current 3v3 deadline, checkpoint, insert fresh hybrid, resume."""
import fcntl
import json
from pathlib import Path
import subprocess
import time

root=Path('artifacts/showdown_rank6_rotation_20261028')
def read(path):return json.loads(path.read_text())
def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)

state=read(root/'rotation.json')
assert state['allocation']=='3v3' and state['stage']=='running',state
deadline=state['visit_deadline_unix'];visit=state['visit']
pending=root/'hybrid_insertion.json'
write(pending,dict(stage='waiting_for_3v3_visit',deadline=deadline,visit=visit))
try:
    while time.time()<deadline:
        if (root/'PAUSE').exists():raise RuntimeError('User paused queue; insertion cancelled')
        time.sleep(min(10,max(0,deadline-time.time())))
    (root/'PAUSE').touch()
    write(pending,dict(stage='waiting_for_checkpoint',deadline=deadline,visit=visit))
    with (root/'owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=read(root/'rotation.json')
        assert state['stage']=='paused',state
        assert not (root/'2v3-hybrid'/'manifest.json').exists(),'Hybrid already started'
        write(root/'rotation_before_hybrid_insertion.json',state)
        write(root/'active_allocations.json',dict(allocations=['3v3','2v3-hybrid','2v4','4v2'],
                                               dispositions={'3v2':'done','2v3':'parked'}))
        state.update(next_index=1,visit=max(visit+1,state['visit']),allocation='2v3-hybrid',
                     visit_started_unix=None,visit_deadline_unix=None,error=None,updated_unix=time.time())
        write(root/'rotation.json',state)
        (root/'PAUSE').unlink()
    # The old tmux session can outlive lock release by a few milliseconds.
    for _ in range(30):
        if subprocess.run(['tmux','has-session','-t','showdown_r6_rotation'],capture_output=True).returncode:break
        time.sleep(1)
    subprocess.run(['bash','scripts/start_showdown_rotation.sh'],check=True)
    write(pending,dict(stage='inserted',time=time.time(),allocation='2v3-hybrid'))
except BaseException as error:
    write(pending,dict(stage='error',error=str(error),time=time.time()))
    raise
