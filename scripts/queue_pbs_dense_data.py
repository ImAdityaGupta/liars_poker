"""Indefinite dense-data learner with bounded recovery and explicit disk state."""
import argparse,json,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    assert json.loads((out/'gates.json').read_text())['passed']
    updates=json.loads((out/'probe.json').read_text())['selected_updates']
    def status(**kw):
        event=dict(**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'supervisor.json',event);print(json.dumps(event),flush=True)
    for attempt in range(3):
        if (out/'PAUSE').exists():status(kind='paused');return
        status(kind='learning',attempt=attempt+1,updates=updates)
        args=[sys.executable,'-u','scripts/run_pbs_dense_data.py','--out',str(out),'--source',a.source,
              '--updates',str(updates),'--tuning',str(out/'batch_tuning.json')]
        with (out/'learner.log').open('a') as f:
            p=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT)
            atomic_json(out/'worker_pid.json',dict(pid=p.pid,args=args));code=p.wait()
        if not code:
            state=json.loads((out/'status.json').read_text())
            status(kind=state.get('kind','exited'),exit_code=code);return
        status(kind='retry_wait',attempt=attempt+1,exit_code=code);time.sleep(30)
    status(kind='failed',reason='Three failures; checkpoint and logs retained')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--source',required=True);main(p.parse_args())
