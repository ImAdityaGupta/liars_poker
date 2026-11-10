"""Switch the cleanly paused Showdown queue to the existing hybrid alone."""
import fcntl
import json
from pathlib import Path
import subprocess
import time

root=Path('/root/liars_poker/artifacts/showdown_rank6_rotation_20261028')
assert (root/'PAUSE').exists()
with (root/'owner.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    state=json.loads((root/'rotation.json').read_text())
    assert state['stage']=='paused',state
    queue=json.loads((root/'active_allocations.json').read_text())
    record=root/'hybrid_only_switch_20261029.json'
    assert not record.exists(),'Already switched; inspect before repeating'
    record.write_text(json.dumps(dict(previous_state=state,previous_queue=queue,time=time.time()),indent=2))
    for name in queue['allocations']:
        if name!='2v3-hybrid':queue.setdefault('dispositions',{})[name]='paused'
    queue['allocations']=['2v3-hybrid']
    queue.setdefault('dispositions',{}).pop('2v3-hybrid',None)
    (root/'active_allocations.json').write_text(json.dumps(queue,indent=2))
    state.update(next_index=0,allocation='2v3-hybrid',visit=state['visit']+1,
                 visit_started_unix=None,visit_deadline_unix=None,error=None,updated_unix=time.time())
    (root/'rotation.json').write_text(json.dumps(state,indent=2))
    (root/'PAUSE').unlink()
for _ in range(30):
    if subprocess.run(['tmux','has-session','-t','showdown_r6_rotation'],capture_output=True).returncode:break
    time.sleep(1)
subprocess.run(['bash','scripts/start_showdown_rotation.sh'],cwd='/root/liars_poker',check=True)
print('Hybrid-only queue launched. Other game checkpoints retained.',flush=True)
