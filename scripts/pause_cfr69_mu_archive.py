"""Pause only the authorized mu runner, retaining resumable column blocks."""
import json, os, signal, time
from pathlib import Path
import psutil

root = Path('/root/liars_poker/artifacts/cfr69_mu_meta_20261026')
state = json.loads((root/'status.json').read_text())
parent = psutil.Process(state['pid'])
assert 'scripts/run_cfr69_mu_meta.py' in parent.cmdline(), parent.cmdline()
(root/'STOP_AFTER_STAGE').touch()
children = parent.children(recursive=True)
audit = [{'pid': p.pid, 'cmd': p.cmdline()} for p in [parent]+children]
# Stop the orchestrator first so a failed child cannot trigger further work.
parent.send_signal(signal.SIGSTOP)
for p in children:
    try: p.send_signal(signal.SIGSTOP)
    except psutil.NoSuchProcess: pass
for p in [parent]+children:
    try: p.kill()
    except psutil.NoSuchProcess: pass
psutil.wait_procs([parent]+children, timeout=10)
os.sync()
state.update(status='paused', updated=time.time(),
             error='User-requested archive/release after mu11; mu12 completed solve retained; partial column resumes using checksummed blocks.')
(root/'status.json').write_text(json.dumps(state,indent=2))
(root/'release_pause.json').write_text(json.dumps(dict(time=time.time(), processes=audit, state=state),indent=2))
print(json.dumps(state))
