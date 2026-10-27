"""User-authorized end of the fixed-target queue after M10; preserve files and resume rho."""
import json, os, signal, subprocess, time
from pathlib import Path

BASE = Path('/root/liars_poker')
attack = BASE/'artifacts/cfr69_two_reply_attack_20261026'
rho = BASE/'artifacts/cfr69_rho_meta_20261026'

def read(path):
    return json.loads(path.read_text())

def write(path, data):
    tmp = path.with_suffix('.handoff.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)

def process(pid):
    try:
        fields = dict(line.split(':', 1) for line in Path(f'/proc/{pid}/status').read_text().splitlines() if ':' in line)
        return int(fields['PPid']), fields['State'].strip()[0]
    except FileNotFoundError:
        return None

state, previous = read(attack/'status.json'), read(rho/'status.json')
assert previous['status'] == 'paused' and previous['stage'] == 'column_b', previous
assert (rho/'attack_pause.json').exists()
assert (attack/'M10/evaluation/paired.json').exists(), 'M10 evaluation incomplete'
assert state['status'] == 'running' and state['stage'] == 'build', state
pid = int(state['pid'])
cmd = Path(f'/proc/{pid}/cmdline').read_bytes()
assert b'run_cfr69_two_reply_queue.py' in cmd and b'cfr69_two_reply_attack_20261026' in cmd
os.kill(pid, signal.SIGSTOP)  # prevent a child exit from advancing the queue
desc, pending = [], [pid]
while pending:
    parent = pending.pop()
    for path in Path('/proc').glob('[0-9]*'):
        child = int(path.name)
        info = process(child)
        if info and info[0] == parent:
            os.kill(child, signal.SIGSTOP)
            desc.append(child)
            pending.append(child)
write(attack/'user_finish_handoff.json', dict(time=time.time(), previous=state,
    rho_before=previous, stopped_pid=pid, descendants=desc,
    reason='User accepted M10 result and requested returning GPU to rho; B/S evaluation queue stopped.'))
for child in reversed(desc):
    try:
        os.kill(child, signal.SIGTERM)
        os.kill(child, signal.SIGCONT)
    except ProcessLookupError:
        pass
os.kill(pid, signal.SIGTERM)
os.kill(pid, signal.SIGCONT)
deadline = time.time()+30
while time.time()<deadline:
    live = [p for p in [pid, *desc] if (info := process(p)) and info[1] != 'Z']
    if not live:
        break
    time.sleep(.5)
assert not live, f'Attack processes still alive; refusing rho overlap: {live}'
state.update(status='stopped', finished=time.time(), error=None,
    note='Stopped by user after completed M10 evaluation; partial B roots retained, S not run. GPU returned to rho.')
write(attack/'status.json', state)
with (attack/'events.jsonl').open('a') as f:
    f.write(json.dumps(dict(status='stopped_by_user', time=time.time(), target=state['target'], stage=state['stage']))+'\n')
result = subprocess.run(['bash','scripts/start_cfr69_rho.sh'], cwd=BASE)
write(attack/'rho_resume.json', dict(time=time.time(), launcher_returncode=result.returncode,
    note='User-requested early handoff after M10; verify live rho progress.'))
assert result.returncode == 0
print(json.dumps(dict(stopped_attack_pid=pid, stopped_descendants=len(desc), rho_launcher_returncode=result.returncode)))
