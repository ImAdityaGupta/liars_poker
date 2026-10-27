"""One resumable 18e ramp8m trainer, GPU fitter and exact CPU evaluator."""
import argparse,fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from liars_poker.training.average_policy_refit import atomic_json

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--hours',type=float,default=20);ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--batch',type=int,default=512);a=ap.parse_args()
    root=a.root.resolve();root.mkdir(parents=True,exist_ok=True)
    lock=(root/'supervisor.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run=root/'ramp8m';children={};files=[];started=time.time()
    runner='scripts/run_cfr_plus_18_root_o4_followup.py'
    for flag in ('STOP_FITTER','STOP_EVALUATOR'):(root/flag).unlink(missing_ok=True)
    def state(status,**kw):
        atomic_json(root/'supervisor.json',dict(status=status,pid=os.getpid(),started=started,
            updated=time.time(),hours=a.hours,threads=a.threads,batch=a.batch,
            children={k:dict(pid=p.pid,exitcode=p.poll()) for k,p in children.items()},**kw))
    def launch(name,command):
        f=(root/(name+'.log')).open('a');files.append(f)
        env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        children[name]=subprocess.Popen([sys.executable,'-u',runner,command,'--output-root',str(root),
            '--allow-exact',*(['--arm','ramp8m','--hours',str(a.hours),'--threads',str(a.threads),
                              '--traversal-batch-size',str(a.batch),'--first-snapshot-minutes','1'] if name=='train' else ['--threads','1'])],
            stdout=f,stderr=subprocess.STDOUT,env=env)
    def stop(sig,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        launch('fit','fit');launch('eval','eval');launch('train','train');state('running')
        while children['train'].poll() is None:
            for name in ('fit','eval'):
                if children[name].poll() is not None:raise RuntimeError(name+' worker exited; inspect '+name+'.log')
            state('running');time.sleep(10)
        summary=json.loads((run/'summary.json').read_text()) if (run/'summary.json').exists() else {}
        if children['train'].returncode or summary.get('status') not in ('complete','paused'):
            raise RuntimeError('Trainer failed; inspect train.log')
        if summary['status']=='paused':state('paused');return
        deadline=time.time()+3600
        while True:
            ready=list((run/'policy_snapshots').glob('*/ONLINE_READY.json'))
            fits=list((run/'policy_snapshots').glob('*/READY.json'))
            count=len((run/'evaluations.jsonl').read_text().splitlines()) if (run/'evaluations.jsonl').exists() else 0
            if len(fits)==len(ready) and count>=len(ready)*2:break
            if time.time()>deadline:raise TimeoutError('Final fit/evaluation failed to drain within 60 minutes')
            if any(children[x].poll() is not None for x in ('fit','eval')):raise RuntimeError('Worker exited during final evaluation')
            state('finishing_evaluations');time.sleep(10)
        state('complete',finished=time.time())
    except BaseException as exc:
        (root/'PAUSE').touch();state('failed',error=str(exc) or type(exc).__name__);raise
    finally:
        train=children.get('train')
        if train and train.poll() is None:
            train.terminate()
            try:train.wait(timeout=180)
            except subprocess.TimeoutExpired:train.kill();train.wait()
        for flag in ('STOP_FITTER','STOP_EVALUATOR'):(root/flag).touch()
        for name,p in children.items():
            if name=='train':continue
            try:p.wait(timeout=120)
            except subprocess.TimeoutExpired:p.terminate();p.wait(timeout=30)
        for f in files:f.close()

if __name__=='__main__':main()
