"""Finite GPU queue; preserve old suspended jobs and stop on any failed gate."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json

OUT = Path('artifacts/pbs_recursive_20261118')
jobs = [('batch',64), ('selection',512), ('compression',512), ('depth',512)]


def state(**kw):
    atomic_json(OUT/'queue.json', dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()), **kw))


def run():
    for pid in (11478,11611,30932,31200):
        path=Path(f'/proc/{pid}/status')
        assert not path.exists() or 'T (stopped)' in path.read_text(), f'Unexpected active job {pid}'
    for mode, updates in jobs:
        if (OUT/'PAUSE').exists(): state(kind='paused', mode=mode); return
        state(kind='running', mode=mode, updates=updates, planned=jobs)
        with (OUT/f'{mode}_worker.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','scripts/run_pbs_recursive_screen.py',
                '--mode',mode,'--updates',str(updates)],stdout=f,stderr=subprocess.STDOUT)
        atomic_json(OUT/'worker_pid.json',dict(pid=child.pid,mode=mode))
        rc=child.wait()
        status=json.loads((OUT/'status.json').read_text())
        if rc or status['kind']!='complete':
            state(kind='failed' if rc else 'paused',mode=mode,exit_code=rc); return
    state(kind='complete',planned=jobs)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if '--launch' in sys.argv:
        for f in ('worker_pid.json','queue_pid.json'):
            if (OUT/f).exists():
                pid=json.loads((OUT/f).read_text())['pid']; path=Path(f'/proc/{pid}/cmdline')
                assert not path.exists() or b'pbs_recursive_screen.py' not in path.read_bytes(), f'Already running {pid}'
        with (OUT/'queue.log').open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',__file__],stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(OUT/'queue_pid.json',dict(pid=child.pid)); print(json.dumps(dict(pid=child.pid)))
    else:
        try: run()
        except Exception:
            import traceback
            state(kind='failed',error=traceback.format_exc()); raise
