"""Finite matched pretraining follow-up; never resumes production learning."""
import argparse,json,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    def log(**kw):
        row=dict(**kw,elapsed=time.perf_counter()-start,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',row);print(json.dumps(row),flush=True)
    after=Path(a.after);log(kind='waiting_for_gameplay_study')
    while True:
        if (after/'failed.json').exists():raise RuntimeError('Prior finite study failed.')
        status=json.loads((after/'status.json').read_text()) if (after/'status.json').exists() else {}
        if status.get('kind')=='complete':break
        time.sleep(10)
    cmd=[sys.executable,'-u','scripts/run_pbs_half_baseline_fit.py','--out',str(out/'fit'),'--steps','40000',
         '--curriculum-screen','artifacts/pbs_shallow_offset_fit_20261114/cache.pt']
    log(kind='matched_fit_start',command=cmd);subprocess.run(cmd,check=True)
    subprocess.run([sys.executable,'scripts/analyze_pbs_half_baseline_fit.py','--out',str(out/'fit')],check=True)
    log(kind='complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--after',required=True);p.add_argument('--detach',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.detach:
        with (out/'runner.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u',__file__,'--out',a.out,'--after',a.after],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=proc.pid)));raise SystemExit(0)
    try:main(a)
    except Exception:
        atomic_json(out/'failed.json',dict(error=traceback.format_exc()));raise
