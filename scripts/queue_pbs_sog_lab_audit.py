"""Finite handoff after the first complete saved dataset; no old artifacts removed."""
import argparse,json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')
def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    with (OUT/'queue.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)
def main(a):
    if a.launch:
        with (OUT/'queue.log').open('a') as f:p=subprocess.Popen([sys.executable,'-u',__file__,'--previous',str(a.previous)],stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        print(p.pid);return
    import torch
    deadline=time.monotonic()+1800
    while True:
        if time.monotonic()>deadline:raise TimeoutError('No completed labels within 30 minutes; no process stopped')
        path=OUT/'labels.pt'
        if path.exists():
            try:
                rows=torch.load(path,map_location='cpu',weights_only=False)
                if len(rows)==1024 and all('v0' in r and 'v1' in r for r in rows):break
            except (EOFError,RuntimeError):pass
        time.sleep(5)
    pidpath=Path(f'/proc/{a.previous}/cmdline')
    if pidpath.exists():
        command=pidpath.read_bytes().replace(b'\0',b' ').decode()
        assert 'run_pbs_sog_learning_lab.py' in command and '--stage fit' not in command,command
        os.kill(a.previous,signal.SIGTERM)
        for _ in range(20):
            if not pidpath.exists():break
            time.sleep(.5)
        else:raise RuntimeError('Old worker has not exited; no overlapping GPU work launched')
    log(stage='dataset_retained',rows=len(rows),message='Superseded confounded subset test; use fixed-group audit')
    for script,arguments in [('run_pbs_sog_learning_lab.py',['--stage','fit']),('run_pbs_sog_teacher_audit.py',[])]:
        log(stage='child_start',script=script)
        with (OUT/(script+'.log')).open('a') as f:p=subprocess.run([sys.executable,'-u','scripts/'+script,*arguments],stdout=f,stderr=f)
        if p.returncode:raise RuntimeError(f'{script} exit {p.returncode}; queue stopped')
        log(stage='child_complete',script=script)
    log(stage='complete')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--previous',type=int,required=True)
    try:main(p.parse_args())
    except Exception:log(stage='failed',error=traceback.format_exc());raise
