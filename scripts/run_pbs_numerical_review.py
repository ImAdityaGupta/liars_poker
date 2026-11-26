"""Finite detached diagnostics, deliberately no learner resume."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.launch:
        with (out/'runner.log').open('a') as log:
            p=subprocess.Popen([sys.executable,'-u',__file__,'--out',str(out)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (out/'runner_pid.json').write_text(json.dumps(dict(pid=p.pid)))
        print(json.dumps(dict(pid=p.pid,out=str(out))));return
    source='artifacts/pbs_strong_B_20261112'
    jobs=[('numerical',['scripts/probe_pbs_numerical_review.py','--source',source,'--out',str(out)],360),
          ('terminal_high_batch',['scripts/benchmark_pbs_terminal.py','--source',source,'--out',str(out/'high_batch'),
              '--remaining','4','6','8','--batches','512','2048','8192','--quality-updates','128','512','--seconds','180'],240),
          ('terminal_extended',['scripts/benchmark_pbs_terminal.py','--source',source,'--out',str(out/'extended'),
              '--remaining','10','12','14','16','--batches','1','2','4','8','16','64','--quality-updates','128','512','--seconds','300'],390)]
    records=[]
    for name,args,timeout in jobs:
        start=time.time();status=dict(stage=name,started=start,completed=records)
        (out/'runner_status.json').write_text(json.dumps(status,indent=2))
        with (out/(name+'.log')).open('w') as f:
            try:code=subprocess.run([sys.executable,'-u',*args],stdout=f,stderr=subprocess.STDOUT,timeout=timeout).returncode
            except subprocess.TimeoutExpired:code='timeout'
        records.append(dict(name=name,exit_code=code,seconds=time.time()-start))
        print(json.dumps(records[-1]),flush=True)
        if code not in (0,'timeout'):break
    (out/'runner_status.json').write_text(json.dumps(dict(stage='complete',completed=records),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--launch',action='store_true');main(p.parse_args())
