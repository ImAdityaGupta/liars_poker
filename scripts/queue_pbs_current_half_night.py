"""Bounded D1 work, mandatory gates, then indefinite resumable learning."""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    def status(**kw):
        kw['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic_json(out/'supervisor.json',kw)
        print(json.dumps(kw),flush=True)
    def job(name,args,limit):
        marker=out/f'{name}_passed.json'
        if marker.exists():return
        status(kind=name)
        with (out/f'{name}.log').open('a') as f:
            p=subprocess.Popen([sys.executable,'-u',*args],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            atomic_json(out/'worker_pid.json',dict(pid=p.pid,stage=name))
            try:code=p.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                code='timeout'
        if code:status(kind='gate_failed',gate=name,exit_code=code);raise RuntimeError(f'{name}: {code}')
        atomic_json(marker,dict(passed=True))
    status(kind='waiting_for_d1_pilot')
    pilot=Path('artifacts/pbs_block_d1_pilot_20261116')
    pid=json.loads((pilot/'launch.json').read_text())['pid']
    deadline=time.monotonic()+4200
    while True:
        try:cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
        except FileNotFoundError:break
        if b'run_pbs_block_d1_pilot.py' not in cmd:break
        if time.monotonic()>deadline:
            os.kill(pid,signal.SIGTERM);status(kind='pilot_time_limit',pid=pid);time.sleep(5);break
        if (out/'PAUSE').exists():status(kind='paused');return
        time.sleep(15)
    status(kind='pilot_finished',result=(pilot/'results.json').exists())
    jobs=[('gpu_smoke',['scripts/run_pbs_current_half_learning.py','--out',str(out/'smoke'),'--smoke'],1800),
          ('resume_gate',['scripts/run_pbs_current_half_learning.py','--out',str(out/'smoke'),'--smoke','--verify-resume'],300),
          ('numerical_and_batch_gate',['scripts/check_pbs_current_half_gpu.py','--out',str(out)],2400)]
    for name,args,limit in jobs:job(name,args,limit)
    for failure in range(3):
        if (out/'PAUSE').exists():status(kind='paused');return
        status(kind='learning',restarts=failure)
        args=[sys.executable,'-u','scripts/run_pbs_current_half_learning.py','--out',str(out),'--initial-eval']
        with (out/'learner.log').open('a') as f:
            p=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT)
            atomic_json(out/'worker_pid.json',dict(pid=p.pid,stage='learning'));code=p.wait()
        if not code:status(kind='learner_exited',exit_code=code);return
        status(kind='retry_wait',exit_code=code,restarts=failure+1);time.sleep(30)
    status(kind='failed',reason='Three failures; checkpoints retained')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_current_half_20261116');main(p.parse_args())
