"""Detached finite supervision pilot, with correctness gate and durable status."""
import argparse,json,subprocess,sys,time
from pathlib import Path


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.launch:
        with (out/'runner.log').open('a') as log:
            p=subprocess.Popen([sys.executable,'-u',__file__,'--out',str(out)]+(['--refine'] if a.refine else []),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (out/'runner_pid.json').write_text(json.dumps(dict(pid=p.pid)))
        print(json.dumps(dict(pid=p.pid,out=str(out))));return
    jobs=[('tests',['-m','pytest','tests/test_pbs_protected_supervision.py','tests/test_pbs_terminal_solver.py','-q'],180),
          ('smoke',['scripts/probe_pbs_protected_supervision.py','--out',str(out/'smoke')],1200)]
    if a.refine:
        jobs=jobs[:1]+[
            ('refine',['scripts/refine_pbs_supervision_pilot.py','--source',str(out.parent/'smoke'),'--out',str(out/'refined')],600),
            ('audit',['scripts/audit_pbs_supervision_pilot.py','--out',str(out/'refined')],120)]
    records=[]
    for name,args,timeout in jobs:
        start=time.time();(out/'runner_status.json').write_text(json.dumps(dict(stage=name,started=start,completed=records)))
        with (out/(name+'.log')).open('w') as f:
            try:code=subprocess.run([sys.executable,'-u',*args],stdout=f,stderr=subprocess.STDOUT,timeout=timeout).returncode
            except subprocess.TimeoutExpired:code='timeout'
        records.append(dict(name=name,exit_code=code,seconds=time.time()-start))
        print(json.dumps(records[-1]),flush=True)
        if code!=0:break
    (out/'runner_status.json').write_text(json.dumps(dict(stage='complete' if records[-1]['exit_code']==0 else 'failed',completed=records),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--launch',action='store_true');p.add_argument('--refine',action='store_true');main(p.parse_args())
