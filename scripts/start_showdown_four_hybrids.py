"""One-time, audited switch from the paused hybrid-only queue to four hybrids."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from liars_poker.eval.neural_snapshot_queue import atomic_json

GAMES=['2v3-hybrid','2v4-hybrid','4v2-hybrid','3v3-hybrid']

def main():
    root=ROOT/'artifacts/showdown_rank6_rotation_20261028'
    record=root/'four_hybrid_switch_20261029.json'
    assert not record.exists(),'Switch already recorded; inspect before retrying'
    assert (root/'PAUSE').exists(),'Cleanly pause the old queue first'
    with (root/'owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=json.loads((root/'rotation.json').read_text())
        queue=json.loads((root/'active_allocations.json').read_text())
        assert state['stage']=='paused',state
        assert (root/'2v3-hybrid/latest_checkpoint.pt.zst').is_file()
        for game in GAMES[1:]:
            assert not (root/game/'manifest.json').exists(),'New hybrid must start fresh'
        for _ in range(20):
            if subprocess.run(['tmux','has-session','-t','showdown_r6_rotation'],capture_output=True).returncode:break
            time.sleep(.25)
        else:raise RuntimeError('Old rotation session has not exited')
        atomic_json(record,dict(previous_state=state,previous_queue=queue,unix=time.time(),
                               allocations=GAMES,visit_minutes=60))
        queue['allocations']=GAMES
        for game in GAMES:queue.setdefault('dispositions',{}).pop(game,None)
        atomic_json(root/'active_allocations.json',queue)
        state.update(stage='reconfigured',next_index=0,allocation=GAMES[0],visit=state.get('visit',0)+1,
                     visit_started_unix=None,visit_deadline_unix=None,error=None,updated_unix=time.time())
        atomic_json(root/'rotation.json',state)
        atomic_json(root/'efficiency.json',dict(tune_inference=True))
        (root/'PAUSE').unlink()
    command=(f'{sys.executable} -u scripts/run_showdown_rotation.py --root {root} --visit-minutes 60 '
             f'--preflight-only >>{root}/rotation.log 2>&1 && '
             f'{sys.executable} -u scripts/run_showdown_rotation.py --root {root} --visit-minutes 60 '
             f'>>{root}/rotation.log 2>&1')
    subprocess.run(['tmux','new-session','-d','-s','showdown_r6_rotation',command],cwd=ROOT,check=True)
    subprocess.run(['tmux','kill-session','-t','showdown_r6_monitor'],capture_output=True)
    command=(f'{sys.executable} -u scripts/monitor_showdown_rotation.py --root {root} --port 18804 '
             f'--visit-minutes 60 --games {" ".join(GAMES)} >>{root}/monitor.log 2>&1')
    subprocess.run(['tmux','new-session','-d','-s','showdown_r6_monitor',command],cwd=ROOT,check=True)
    print('Four-hybrid preflights launched; 60-minute rotation follows automatically.',flush=True)

if __name__=='__main__':main()
