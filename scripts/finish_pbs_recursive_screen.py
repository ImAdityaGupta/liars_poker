"""Wait for the finite benchmark queue, then finish high-batch and play gates."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_recursive_20261118')


def run(pid):
    path=Path(f'/proc/{pid}/cmdline')
    while path.exists():
        if b'queue_pbs_recursive_screen.py' not in path.read_bytes():break
        time.sleep(10)
    status=json.loads((OUT/'queue.json').read_text())
    if status['kind']!='complete':raise RuntimeError(f'Benchmark queue did not complete: {status}')
    jobs=[['scripts/run_pbs_recursive_screen.py','--mode','batch-high','--updates','64'],
          ['scripts/smoke_pbs_compact_block.py'],['scripts/report_pbs_recursive_screen.py']]
    for job in jobs:
        atomic_json(OUT/'followup.json',dict(kind='running',job=job,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        with (OUT/'followup_worker.log').open('a') as f:
            result=subprocess.run([sys.executable,'-u',*job],stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'Followup failed: {job}')
    atomic_json(OUT/'followup.json',dict(kind='complete',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int,required=True);p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        record=OUT/'followup_pid.json'
        if record.exists():
            old=json.loads(record.read_text())['pid'];path=Path(f'/proc/{old}/cmdline')
            assert not path.exists() or b'finish_pbs_recursive_screen.py' not in path.read_bytes(),'Followup already running'
        with (OUT/'followup.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',__file__,'--wait-pid',str(a.wait_pid)],
                stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(record,dict(pid=child.pid));print(json.dumps(dict(pid=child.pid)))
    else:
        try:run(a.wait_pid)
        except Exception:
            import traceback
            atomic_json(OUT/'followup.json',dict(kind='failed',error=traceback.format_exc()));raise
