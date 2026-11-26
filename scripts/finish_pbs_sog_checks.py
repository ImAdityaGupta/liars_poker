"""Finite final checks, serialized after the active throughput gate."""
import argparse,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_sog_20261120'
def status(stage,**kw):
    v=dict(stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    (OUT/'validation_status.json').write_text(json.dumps(v,indent=2));print(json.dumps(v),flush=True)
def main(a):
    if a.launch:
        with (OUT/'final_checks.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u',__file__,'--wait-pid',str(a.wait_pid)],
                cwd=ROOT,stdout=f,stderr=f,start_new_session=True,stdin=subprocess.DEVNULL)
        print(q.pid);return
    while Path(f'/proc/{a.wait_pid}/stat').exists():
        if Path(f'/proc/{a.wait_pid}/stat').read_text().split(') ',1)[1].split()[0]=='Z':break
        time.sleep(5)
    commands=[['-m','pytest','tests/test_pbs_sog.py','-q'],
        ['scripts/validate_pbs_sog_runtime.py','--parity-only'],
        ['scripts/benchmark_pbs_sog_calls.py'],
        ['scripts/run_pbs_sog.py','--out','artifacts/pbs_sog_final_smoke_20261121','--smoke','--rounds','1',
         '--updates','32','--opening-updates','64','--teacher-updates','64','--games','3','--labels','48',
         '--fit-steps','8','--eval-games','2','--d1-games','2','--passes','1','--extra-edges','1024','--terminal-cutoff','6']]
    for cmd in commands:
        status('final_checks',command=cmd)
        subprocess.run([sys.executable,'-u',*cmd],cwd=ROOT,check=True)
    # Fresh process resumes without replaying or losing completed evaluations.
    resume=commands[-1].copy();resume[resume.index('--rounds')+1]='0'
    subprocess.run([sys.executable,'-u',*resume],cwd=ROOT,check=True)
    status('ready_for_learning')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int,required=True);p.add_argument('--launch',action='store_true')
    try:main(p.parse_args())
    except Exception as exc:status('failed',error=repr(exc));raise
