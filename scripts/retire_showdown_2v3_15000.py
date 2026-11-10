"""Retire 2v3 only after its final O4 publication/evaluation and a clean pause."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from liars_poker.eval.neural_snapshot_queue import atomic_json

def read(path):return json.loads(path.read_text())

def main():
    root=ROOT/'artifacts/showdown_rank6_rotation_20261028'
    run=root/'2v3-hybrid'
    audit=root/'retire_2v3_15000_20261029.json'
    assert (root/'PAUSE').exists(),'Pause queue before retirement'
    assert not audit.exists(),'Retirement already recorded; inspect before retrying'
    with (root/'owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=read(root/'rotation.json');queue=read(root/'active_allocations.json')
        assert state['stage']=='paused',state
        ready=read(run/'snapshots/00015000i/READY.json')
        evaluation=read(run/'sampled_evaluation/00015000i/summary.json')
        assert ready['iteration']==15000
        assert evaluation['iteration']==15000 and evaluation['games_per_seat']>=1048576
        assert (run/'snapshots/00015000i/average_policy/hybrid_prefix.pt').is_file()
        assert (run/'latest_checkpoint.pt.zst').is_file()
        remaining=['2v4-hybrid','4v2-hybrid','3v3-hybrid']
        assert queue['allocations']==['2v3-hybrid',*remaining],queue
        for _ in range(40):
            if subprocess.run(['tmux','has-session','-t','showdown_r6_rotation'],capture_output=True).returncode:break
            time.sleep(.25)
        else:raise RuntimeError('Old queue session has not exited')
        atomic_json(audit,dict(unix=time.time(),previous_state=state,previous_queue=queue,
            previous_publication=read(run/'publication_loop.json'),checkpoint_summary=read(run/'summary.json'),
            final_evaluation=evaluation,allocations=remaining,visit_minutes=60))
        queue['allocations']=remaining
        queue.setdefault('dispositions',{})['2v3-hybrid']='Parked: 15,000 O4 + evaluation complete'
        atomic_json(root/'active_allocations.json',queue)
        atomic_json(run/'publication_loop.json',dict(stage='complete',boundary=15000,
            continuous=False,updated_unix=time.time(),retired=True,games_per_seat=evaluation['games_per_seat']))
        state.update(stage='reconfigured',next_index=0,allocation=remaining[0],visit=state['visit']+1,
            visit_started_unix=None,visit_deadline_unix=None,error=None,updated_unix=time.time())
        atomic_json(root/'rotation.json',state)
        (root/'PAUSE').unlink()
    command=(f'{sys.executable} -u scripts/run_showdown_rotation.py --root {root} --visit-minutes 60 '
             f'>>{root}/rotation.log 2>&1')
    subprocess.run(['tmux','new-session','-d','-s','showdown_r6_rotation',command],cwd=ROOT,check=True)
    print(json.dumps(dict(retired='2v3-hybrid',boundary=15000,allocations=remaining,
        games_per_seat=evaluation['games_per_seat'],gap=evaluation['exploitability_estimate'])),flush=True)

if __name__=='__main__':main()
