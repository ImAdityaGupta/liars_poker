"""Finite sequential research queue; never overlaps GPU workers."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    def status(kind,**kw):
        z=dict(kind=kind,**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'queue.json',z);print(json.dumps(z),flush=True)
    while True:
        p=out/'diagnosis/results.json'
        if p.exists() and json.loads(p.read_text()).get('complete'):break
        if (out/'diagnosis/failed.json').exists():status('failed',stage='diagnosis');return
        status('waiting_for_diagnosis');time.sleep(20)
    for name,script in [('explicit_half','probe_pbs_half_explicit_game.py'),('preparation','prepare_pbs_call_teacher_learning.py')]:
        folder=out/name;folder.mkdir(exist_ok=True);p=folder/'results.json'
        if p.exists() and json.loads(p.read_text()).get('complete'):continue
        status('running',stage=name)
        with (folder/'runner.log').open('a') as f:
            r=subprocess.run([sys.executable,'-u','scripts/'+script,'--out',str(folder)],stdout=f,stderr=subprocess.STDOUT)
        if r.returncode:status('failed',stage=name,exit_code=r.returncode);return
    status('ready_for_learning_review')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_call_teacher_20261115');p.add_argument('--detach',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.detach:
        # Replace only the previously verified WAITING preparation process.
        # Its GPU lock has not been acquired, and it has produced no data.
        for path in Path('/proc').glob('[0-9]*/cmdline'):
            try:cmd=path.read_bytes().replace(b'\0',b' ').decode()
            except (OSError,UnicodeError):continue
            if 'prepare_pbs_call_teacher_learning.py' in cmd and path.parent.name=='1472':
                assert not (out/'preparation/status.json').exists(), 'Preparation already started; do not interrupt'
                os.kill(1472,15)
        with (out/'queue.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',__file__,'--out',a.out],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=child.pid)));raise SystemExit
    main(a)
