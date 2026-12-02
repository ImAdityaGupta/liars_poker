"""Start the waiting follow-up supervisor once; no overlapping GPU child."""
import json,os,subprocess,sys
from pathlib import Path
from scripts.pbs_six_frontier_study import OUT,ROOT,atomic

def main():
    path=OUT/'followup_supervisor.json'
    if path.exists():
        old=json.loads(path.read_text());proc=Path(f"/proc/{old['pid']}/cmdline")
        if proc.exists() and b'scripts.queue_six_frontier_followup' in proc.read_bytes():
            print(json.dumps(old));return
        raise RuntimeError('A previous follow-up supervisor exists; inspect before restarting')
    stage=json.loads((OUT/'queue.json').read_text())['stage']
    assert stage=='branch200',stage
    with (OUT/'followup.log').open('ab',buffering=0) as f:
        p=subprocess.Popen([sys.executable,'-m','scripts.queue_six_frontier_followup'],cwd=ROOT,
            env=dict(os.environ,LD_LIBRARY_PATH='/usr/lib/x86_64-linux-gnu'),
            stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    result=dict(pid=p.pid,waiting_for='Primary queue lock; no GPU work until primary study completes',
        plan=['independent prediction test','direct source matchup top-up','N2 top-ups if time permits'])
    atomic(path,result);print(json.dumps(result))

if __name__=='__main__':main()
