"""Finish the active gate, then retry the repaired scorer before learning."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
out=Path('artifacts/pbs_current_half_20261116')
worker=json.loads((out/'worker_pid.json').read_text());assert worker['stage']=='numerical_and_batch_gate'
pid=worker['pid'];deadline=time.monotonic()+1800
while time.monotonic()<deadline:
    stat=Path(f'/proc/{pid}/stat')
    if not stat.exists():raise RuntimeError('Gate vanished without observed exit status')
    fields=stat.read_text().split(') ',1)[1].split()
    if fields[0]=='Z':
        assert int(fields[49])==0,('Gate exit status',fields[49]);break
    time.sleep(10)
else:raise RuntimeError('Gate did not finish')
assert json.loads((out/'numerical_gate.json').read_text())['passed']
assert len(json.loads((out/'batch_tuning.json').read_text())['chosen'])==3
assert json.loads((out/'gate_progress.json').read_text())['kind']=='numerical_and_batch_checks_complete'
(out/'numerical_and_batch_gate_passed.json').write_text(json.dumps(dict(passed=True)))
parent=json.loads((out/'launch.json').read_text())['queue_pid']
assert b'queue_pbs_current_half_night.py' in Path(f'/proc/{parent}/cmdline').read_bytes()
os.kill(parent,signal.SIGTERM);os.kill(parent,signal.SIGCONT);time.sleep(2)
note='''
### 16 November: cached scorer diagnostic repaired

A restarted pilot found a second scorer-only bug: a disk-cached attacker
decision did not load the reach moments needed by the optional support audit.
The audit now explicitly requests those cached moments. A fresh-population
disk-cache replay test passes in both seats. No invalid score is reported.
The neural smoke, resume and GPU numerical/batch gates passed independently.
The repaired pilot precedes learning; passed gates are reused.
'''
for name in ('2026-11-16_04-08-00_5v5_block_aware_d1.md','2026-11-16_04-50-00_5v5_current_half_correction_overnight.md'):
    with (Path('docs/experiments/showdown_rank6')/name).open('a') as f:f.write(note)
subprocess.run([sys.executable,'scripts/launch_pbs_d1_pilot.py'],check=True)
subprocess.run([sys.executable,'scripts/launch_pbs_current_half_night.py'],check=True)
