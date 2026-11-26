"""Temporarily suspend the known lab child; always resume it after the audit."""
import argparse,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')


def main(a):
    if a.launch:
        with (OUT/f'priority_audit_{a.audit}.log').open('a') as f:p=subprocess.Popen([sys.executable,'-u',__file__,'--pid',str(a.pid),'--audit',a.audit],stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        print(p.pid);return
    cmd=Path(f'/proc/{a.pid}/cmdline').read_bytes().decode()
    assert 'scripts/run_pbs_sog_matrix_cycles.py' in cmd,'Unexpected process; refuse suspension'
    os.kill(a.pid,signal.SIGSTOP)
    try:
        time.sleep(5)
        script={'d1':'audit_pbs_sog_d1_numerics.py','zero_range':'audit_pbs_sog_zero_range_targets.py'}[a.audit]
        r=subprocess.run([sys.executable,'-u','scripts/'+script],timeout=600)
        if r.returncode:raise RuntimeError(f'Numerical audit failed {r.returncode}')
    finally:
        if Path(f'/proc/{a.pid}').exists():os.kill(a.pid,signal.SIGCONT)
        print('Original learning worker resumed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);p.add_argument('--launch',action='store_true')
    p.add_argument('--audit',choices=['d1','zero_range'],default='d1');main(p.parse_args())
