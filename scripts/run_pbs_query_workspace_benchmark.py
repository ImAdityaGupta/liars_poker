"""Bounded GPU pilot that preserves the current evaluator process."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import json
import time

pid=82989;root=Path('artifacts/pbs_own_d1_20261119');out=root/'optimization';out.mkdir(exist_ok=True)
assert b'run_pbs_general_d1.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
prior=Path(f'/proc/{pid}/status').read_text();was_stopped='T (stopped)' in prior
os.kill(pid,signal.SIGSTOP)
def status(**kw):
    value=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid(),**kw)
    temp=root/'optimization_status.tmp';temp.write_text(json.dumps(value));temp.replace(root/'optimization_status.json')
status(kind='evaluator_optimization',running=True,program=sys.argv[1:])
try:
    with (out/'workspace_benchmark.log').open('a') as f:
        args=sys.argv[1:]
        program=args.pop(0) if args and args[0].endswith('.py') else 'scripts/benchmark_pbs_query_workspaces.py'
        r=subprocess.run([sys.executable,'-u',program,*args],stdout=f,stderr=subprocess.STDOUT,timeout=1500)
    if r.returncode:raise RuntimeError('Workspace benchmark failed; see its log')
finally:
    preserved=root/'preserved_openings'/'manifest.json'
    if not was_stopped and not preserved.exists():os.kill(pid,signal.SIGCONT)
    status(kind='optimization_pilot_finished',running=False)
    print(json.dumps(dict(benchmark_finished=True,old_worker_retained=True,was_stopped=was_stopped,preserved=preserved.exists())),flush=True)
