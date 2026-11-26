"""Detached launcher; each worker owns the existing exclusive GPU lock."""
import argparse,json,subprocess,sys
from pathlib import Path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--worker',default='scripts/run_pbs_adaptive_call_study.py')
    a,extra=p.parse_known_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    args=[sys.executable,'-u',a.worker,'--out',str(out),*extra]
    with (out/'runner.log').open('a') as log:
        child=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    record=dict(pid=child.pid,args=args);(out/'runner_pid.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record))
