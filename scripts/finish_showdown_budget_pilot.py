"""Narrow the paused broad sweep to one representative game, then resume training."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from liars_poker.eval.neural_snapshot_queue import atomic_json

def main():
    root=REPO/'artifacts/showdown_rank6_hybrid34_20261029'
    output=root/'budget_sweep_8_12_16m'
    pid=int(sys.argv[1])
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    assert b'scripts/sweep_showdown_hybrid34_budgets.py' in cmd,cmd
    children=[]
    for line in subprocess.check_output(['ps','-eo','pid,ppid'],text=True).splitlines()[1:]:
        child,parent=map(int,line.split())
        if parent==pid:children.append(child)
    # The parent is SIGSTOPped, so no new arm can race this bounded finish.
    deadline=time.time()+300
    while any(Path(f'/proc/{p}/stat').exists() and Path(f'/proc/{p}/stat').read_text().split()[2]!='Z' for p in children):
        if time.time()>deadline:raise TimeoutError('Current benchmark has not exited')
        time.sleep(2)
    os.kill(pid,signal.SIGTERM)
    os.kill(pid,signal.SIGCONT)
    time.sleep(1)
    lock=(root/'owner.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    result=json.loads((output/'summary.json').read_text())
    result.update(scope='Representative 3v4 only; bounded high-throughput batches',stage='running')
    run=root/'3v4-hybrid'
    try:
        for target,batch,roots in [(12_000_000,8192,16980),(16_000_000,8192,22640),(16_000_000,16384,22640)]:
            arm=output/'3v4-hybrid'/str(target)/str(batch);arm.mkdir(parents=True,exist_ok=True)
            result['current']=dict(target=target,batch=batch)
            atomic_json(output/'summary.json',result)
            with (arm/'worker.log').open('w') as log:
                child=subprocess.run([sys.executable,'-u','scripts/benchmark_showdown_checkpoint_batches.py',
                    '--source',str(run),'--output',str(arm),'--batch',str(batch),
                    '--roots',str(roots),'--roots-p2',str(roots),'--updates','9'],
                    cwd=REPO,stdout=log,stderr=subprocess.STDOUT,timeout=180)
            if child.returncode:
                log=(arm/'worker.log').read_text()
                if 'torch.OutOfMemoryError' not in log and 'CUDA out of memory' not in log:
                    raise RuntimeError(f'Unexpected benchmark error: {arm}')
            print(json.dumps(dict(target=target,batch=batch,returncode=child.returncode)),flush=True)
        result['stage']='complete'
    except BaseException as error:
        result.update(stage='error',error=repr(error));raise
    finally:
        result['arms']=[]
        for path in sorted((output/'3v4-hybrid').glob('*/*/result_*.json')):
            row=json.loads(path.read_text())['summary']
            result['arms'].append(dict(game='3v4-hybrid',target=int(path.parent.parent.name),**row))
        result['finished']=time.time();atomic_json(output/'summary.json',result)
        (root/'PAUSE').unlink()
        lock.close()
        command=(f'{sys.executable} -u scripts/run_showdown_rotation.py --root {root} '
                 f'--visit-minutes 60 >>{root}/rotation.log 2>&1')
        subprocess.run(['tmux','new-session','-d','-s','showdown_hybrid34',command],cwd=REPO,check=True)
        print('Production queue resumed',flush=True)

if __name__=='__main__':main()
