"""Isolated 8/12/16M budget sweep; resumes the paused production queue afterward."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from liars_poker.eval.neural_snapshot_queue import atomic_json


def main():
    root=REPO/'artifacts/showdown_rank6_hybrid34_20261029'
    output=root/'budget_sweep_8_12_16m'
    output.mkdir(exist_ok=True)
    lock=(root/'owner.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=json.loads((root/'rotation.json').read_text())
    assert state['stage']=='paused' and (root/'PAUSE').exists()
    assert subprocess.run(['tmux','has-session','-t','=showdown_hybrid34'],capture_output=True).returncode!=0
    result=dict(started=time.time(),rotation_before=state,arms=[],stage='running')
    try:
        for name in ('3v4-hybrid','4v3-hybrid'):
            run=root/name
            latest=json.loads((run/'training.jsonl').read_text().splitlines()[-1])
            base=latest['roots_by_player']
            base_edges=latest['edge_controller']['last_mean_edges']
            inference=json.loads((run/'inference_tuning.json').read_text())['selected']
            for target in (8_000_000,12_000_000,16_000_000):
                roots=[round(n*target/base_edges) for n in base]
                for batch in (4096,8192,16384,32768):
                    arm=output/name/str(target)/str(batch)
                    arm.mkdir(parents=True,exist_ok=True)
                    result['current']=dict(game=name,target=target,batch=batch,roots=roots)
                    atomic_json(output/'summary.json',result)
                    start=time.time()
                    with (arm/'worker.log').open('w') as log:
                        process=subprocess.run([sys.executable,'-u','scripts/benchmark_showdown_checkpoint_batches.py',
                            '--source',str(run),'--output',str(arm),'--batch',str(batch),
                            '--roots',str(roots[0]),'--roots-p2',str(roots[1]),'--updates','9',
                            '--inference-rows',str(inference)],cwd=REPO,stdout=log,stderr=subprocess.STDOUT,
                            timeout=300)
                    row=dict(**result['current'],wall_s=time.time()-start,returncode=process.returncode)
                    if process.returncode:
                        error=(arm/'worker.log').read_text()
                        if 'torch.OutOfMemoryError' not in error and 'CUDA out of memory' not in error:
                            raise RuntimeError(f'Unexpected benchmark failure: {arm}')
                        row['oom']=True
                    else:
                        row.update(json.loads((arm/f'result_{batch}.json').read_text())['summary'])
                    result['arms'].append(row)
                    atomic_json(output/'summary.json',result)
                    print(json.dumps(row),flush=True)
                    if process.returncode or batch>=max(roots):break
        result['stage']='complete'
    except BaseException as error:
        result.update(stage='error',error=repr(error))
        raise
    finally:
        result['finished']=time.time()
        atomic_json(output/'summary.json',result)
        # Benchmark arms only mutate scratch directories. Preserve production
        # checkpoint, target, batch choices and remaining visit duration.
        (root/'PAUSE').unlink()
        lock.close()
        command=(f'{sys.executable} -u scripts/run_showdown_rotation.py --root {root} '
                 f'--visit-minutes 60 >>{root}/rotation.log 2>&1')
        subprocess.run(['tmux','new-session','-d','-s','showdown_hybrid34',command],cwd=REPO,check=True)
        print('Production queue resumed',flush=True)


if __name__=='__main__':main()
