"""Wait for the requested clean pause, then give the hybrid the next visit."""
import fcntl,json,subprocess,time
from pathlib import Path
root=Path('artifacts/showdown_rank6_rotation_20261028')
assert (root/'PAUSE').exists(),'Request a clean pause before switching'
with (root/'owner.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    state=json.loads((root/'rotation.json').read_text())
    assert state['stage']=='paused' and state['allocation']=='2v4',state
    backup=root/'2v4_pause_for_hybrid.json'
    assert not backup.exists(),'Inspect existing switch before repeating'
    backup.write_text(json.dumps(state,indent=2))
    config=json.loads((root/'active_allocations.json').read_text())
    config['allocations']=[name for name in config['allocations'] if name!='2v4']
    config.setdefault('dispositions',{})['2v4']='paused'
    (root/'active_allocations.json').write_text(json.dumps(config,indent=2))
    queue=config['allocations']
    state.update(next_index=queue.index('2v3-hybrid'),allocation='2v3-hybrid',visit=state['visit']+1,
                 visit_started_unix=None,visit_deadline_unix=None,updated_unix=time.time(),error=None)
    (root/'rotation.json').write_text(json.dumps(state,indent=2))
    (root/'PAUSE').unlink()
for _ in range(30):
    if subprocess.run(['tmux','has-session','-t','showdown_r6_rotation'],capture_output=True).returncode:break
    time.sleep(1)
subprocess.run(['bash','scripts/start_showdown_rotation.sh'],check=True)
print('Hybrid selected; 2v4 checkpoint retained and removed from active rotation.')
