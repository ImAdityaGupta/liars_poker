"""Restart only this experiment's read-only dashboard, preserving the worker."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

os.chdir(Path(__file__).resolve().parents[1])
out = Path('artifacts/pbs_half_four_20261116')
stopped = []
for p in Path('/proc').iterdir():
    if not p.name.isdigit():
        continue
    try:
        args = (p/'cmdline').read_bytes().split(b'\0')
        if any(a.decode(errors='replace').endswith('/monitor_pbs_half_four.py') for a in args):
            os.kill(int(p.name), signal.SIGTERM)
            stopped.append(int(p.name))
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass
time.sleep(1)
with (out/'dashboard.log').open('a') as f:
    p = subprocess.Popen([sys.executable, '-u', 'scripts/monitor_pbs_half_four.py'],
                         stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
time.sleep(1)
assert p.poll() is None, (out/'dashboard.log').read_text()[-3000:]
state = dict(stopped=stopped, dashboard_pid=p.pid,
             utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
(out/'dashboard_restart.json').write_text(json.dumps(state, indent=2))
report = Path('docs/experiments/showdown_rank6/2026-11-16_02-43-27_5v5_exact_half_four_ply_blocks.md')
if '--repair-note' in sys.argv:
  with report.open('a', encoding='utf8') as f:
    f.write('\n\n### '+state['utc']+' — dashboard repair\n\n'
            'The page was stuck at Loading because an embedded JavaScript newline was '
            'not escaped in the deployed server. Replaced it with an explicit character '
            'code and added overall scored-trajectory progress. Only the dashboard '
            'was restarted; GPU evaluation continued uninterrupted. At 32 trajectories '
            'per seat, controlled wins were P1 50.980% [49.882,52.078] and '
            'P2 50.185% [49.180,51.189]; these are preliminary.\n')
print(json.dumps(state))
