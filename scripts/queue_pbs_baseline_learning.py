"""Durable finite gates followed by an indefinite, resumable learner."""
import argparse,json,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    def status(**kw):
        row=dict(**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'supervisor.json',row);print(json.dumps(row),flush=True)
    study=Path(a.study)
    status(kind='waiting_for_deterministic_evaluation',study=str(study))
    while not (study/'results.json').exists():
        if (study/'failed.json').exists():status(kind='study_failed',detail=json.loads((study/'failed.json').read_text()));return
        if (out/'PAUSE').exists():status(kind='paused');return
        time.sleep(20)
    jobs=[('gpu_smoke',['scripts/run_pbs_baseline_learning.py','--out',str(out/'smoke'),'--smoke']),
          ('resume_gate',['scripts/run_pbs_baseline_learning.py','--out',str(out/'smoke'),'--smoke','--verify-resume']),
          ('numerical_gate',['scripts/probe_pbs_half_learning_numerics.py','--out',str(out)])]
    for name,args in jobs:
        marker=out/(name+'_passed.json')
        if marker.exists():continue
        status(kind=name)
        with (out/(name+'.log')).open('a') as f:
            try:code=subprocess.run([sys.executable,'-u',*args],stdout=f,stderr=subprocess.STDOUT,timeout=1800).returncode
            except subprocess.TimeoutExpired:code='timeout'
        if code!=0:status(kind='gate_failed',gate=name,exit_code=code);return
        atomic_json(marker,dict(passed=True))
    if a.gates_only:status(kind='gates_complete');return
    failures=0
    while True:
        if (out/'PAUSE').exists():status(kind='paused');return
        args=[sys.executable,'-u','scripts/run_pbs_baseline_learning.py','--out',str(out)]
        status(kind='learning',restarts=failures)
        with (out/'learner.log').open('a') as f:
            child=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT)
            atomic_json(out/'learner_pid.json',dict(pid=child.pid));code=child.wait()
        if code==0:status(kind='learner_exited',exit_code=code);return
        failures+=1
        if failures>=3:status(kind='failed',exit_code=code,reason='Three worker failures; checkpoints retained');return
        status(kind='retry_wait',exit_code=code,restarts=failures);time.sleep(30)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--study',default='artifacts/pbs_baseline_search_20261115');p.add_argument('--gates-only',action='store_true')
    main(p.parse_args())
