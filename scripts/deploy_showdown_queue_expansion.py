"""Apply the authorized October30 queue changes only after clean checkpointing."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/root/liars_poker')
sys.path.insert(0,str(ROOT))
from scripts.showdown_gap_stop import retire_if_goal_met

def read(path):return json.loads(path.read_text()) if path.exists() else {}
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)
def call(args):subprocess.run(args,cwd=ROOT,check=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('machine',choices=['replacement','hybrid35']);a=p.parse_args()
    fresh=a.machine=='hybrid35'
    queue=ROOT/'artifacts'/('showdown_rank6_hybrid34_20261029' if fresh else 'showdown_rank6_rotation_20261028')
    session='showdown_hybrid34' if fresh else 'showdown_r6_rotation'
    monitor='showdown_hybrid34_monitor' if fresh else 'showdown_r6_monitor'
    port=18805 if fresh else 18804
    with (queue/'owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert (queue/'PAUSE').exists() and read(queue/'rotation.json')['stage']=='paused'
        previous=read(queue/'rotation.json');config=read(queue/'active_allocations.json')
        save(queue/'queue_change_before_20261030.json',dict(state=previous,queue=config))
        if fresh:
            names=['4v3-hybrid','5v3-hybrid','3v5-hybrid']
            config['allocations']=names
            config.setdefault('dispositions',{})['3v4-hybrid']='Parked: completed 22,500 D1 gap 0.4992%'
            for name in ('3v4-hybrid','4v3-hybrid'):
                save(queue/name/'edge_target.json',dict(edge_target=8000000,reason='Preserve mature game budget'))
            # A shared 8M override would bypass the fresh games' 1M/2M/4M ramp.
            if (queue/'edge_target.json').exists():
                assert not (queue/'edge_target_before_five_card_20261030.json').exists()
                (queue/'edge_target.json').rename(queue/'edge_target_before_five_card_20261030.json')
            save(queue/'rotation.json',dict(stage='queue_changed',allocation=names[0],next_index=0,
                 visit=previous.get('visit',0)+1,updated_unix=time.time()))
            games=names+['3v4-hybrid']
        else:
            names=config['allocations']
            for name in ('2v4-hybrid','3v3-hybrid'):
                save(queue/name/'stop_when_gap.json',dict(gap=.005,games_per_seat=1048576,
                     reason='User: park permanently on first completed evaluation crossing 0.5%'))
                retire_if_goal_met(queue/name)
            games=names+['4v2-hybrid','2v3-hybrid','3v2']
        save(queue/'active_allocations.json',config)
        save(queue/'efficiency.json',dict(tune_inference=True))
        # Stop only the old read-only monitor; training already released owner.lock.
        subprocess.run(['tmux','kill-session','-t',monitor],cwd=ROOT,check=False)
        assert subprocess.run(['tmux','has-session','-t',session],capture_output=True).returncode!=0
        (queue/'PAUSE').unlink()
    command=f'{sys.executable} -u scripts/run_showdown_rotation.py --root {queue} --visit-minutes 60 >>{queue}/rotation.log 2>&1'
    call(['tmux','new-session','-d','-s',session,command])
    command=f'{sys.executable} -u scripts/monitor_showdown_rotation.py --root {queue} --port {port} --visit-minutes 60 --games {" ".join(games)} >>{queue}/monitor.log 2>&1'
    call(['tmux','new-session','-d','-s',monitor,command])
    save(queue/'queue_change_20261030.json',dict(active=names,display=games,port=port,launched_unix=time.time()))
    print(json.dumps(dict(active=names,port=port)),flush=True)

if __name__=='__main__':main()
