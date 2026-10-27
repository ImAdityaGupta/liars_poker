"""Restart only the verified attacker build, preserving every completed root."""
import json,os,signal,subprocess,time
from pathlib import Path
from profile_cfr69_two_reply import descendants

root=Path('artifacts/cfr69_two_reply_attack_20261026')
checks=json.loads((root/'shortcut_checks.json').read_text())
assert len(checks)==12 and all(x['same_actions'] and x['max_value_error']<3e-6 for x in checks)
state=json.loads((root/'status.json').read_text());pid=int(state['pid'])
assert state['status']=='running' and state['stage']=='build'
assert b'run_cfr69_two_reply_queue.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
os.kill(pid,signal.SIGSTOP)
children=descendants(pid)[1:]
before=json.loads((root/state['target']/'progress.json').read_text())
record=dict(time=time.time(),prior_state=state,prior_progress=before,pid=pid,children=children,
            reason='Enable validated exact CALL/terminal shortcuts; all completed roots reused')
(root/'shortcut_restart.json').write_text(json.dumps(record,indent=2))
# Deliberately bypass the queue's finally block: rho must stay paused while
# the replacement attacker queue continues. Scope is this verified PID tree.
os.kill(pid,signal.SIGKILL)
for p in reversed(children):
    try:os.kill(p,signal.SIGKILL)
    except ProcessLookupError:pass
for _ in range(50):
    check=subprocess.run(['tmux','has-session','-t','=cfr69_two_reply'],capture_output=True)
    if check.returncode:break
    time.sleep(.1)
else:raise RuntimeError('Attacker tmux has not exited; do not launch competing queue')
subprocess.run(['bash','scripts/start_cfr69_two_reply.sh'],check=True)
print(json.dumps(record),flush=True)
