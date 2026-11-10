"""Backfill fork precision under the GPU owner lock, then resume rotation."""
import argparse,fcntl,json,shlex,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from liars_poker.eval.neural_snapshot_queue import atomic_json,snapshot_jobs

NAMES=('4v5-control','4v5-lower-lr','4v5-more-regret')
GAMES=4194304
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def main():
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    root=ROOT/'artifacts/showdown_rank6_hybrid45_20261031'
    state=root/'fork_precision_status.json'
    if a.launch:
        assert subprocess.run(['tmux','has-session','-t','=showdown_fork_precision'],capture_output=True).returncode!=0
        assert not (root/'PAUSE').exists(), 'Queue already paused: investigate before claiming pause ownership'
        for name in NAMES:atomic_json(root/name/'evaluation_games.json',dict(games_per_seat=GAMES))
        jobs=[]
        for name in NAMES:
            for job in snapshot_jobs(root/name):
                if job['iteration']>37408:jobs.append(dict(name=name,iteration=job['iteration']))
        common=[j for j in snapshot_jobs(root/'4v5-hybrid') if j['iteration']<=37408]
        jobs.append(dict(name='4v5-hybrid',iteration=max(j['iteration'] for j in common)))
        # Score latest fork publications first, then earlier points and shared prefix.
        jobs.sort(key=lambda j:(j['name']=='4v5-hybrid',-j['iteration'],j['name']))
        atomic_json(root/'fork_precision_plan.json',dict(jobs=jobs,games_per_seat=GAMES))
        atomic_json(state,dict(stage='waiting_for_checkpoint',jobs=jobs,games_per_seat=GAMES,updated_unix=time.time()))
        (root/'PAUSE').touch()
        cmd=f'cd {ROOT} && '+shlex.join([sys.executable,'-u',str(Path(__file__).resolve())])+f' >>{root}/fork_precision.log 2>&1'
        subprocess.run(['tmux','new-session','-d','-s','showdown_fork_precision',cmd],check=True)
        print(json.dumps(dict(queued=jobs,games_per_seat=GAMES)));return
    with (root/'fork_precision.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (root/'owner.lock').open('a') as gpu:
            fcntl.flock(gpu,fcntl.LOCK_EX)
            assert read(root/'rotation.json').get('stage')=='paused'
            jobs=read(root/'fork_precision_plan.json')['jobs']
            try:
                for i,job in enumerate(jobs):
                    run=root/job['name'];had_pause=(run/'PAUSE').exists()
                    atomic_json(state,dict(stage='evaluating',job=i+1,total=len(jobs),**job,games_per_seat=GAMES,updated_unix=time.time()))
                    (run/'PAUSE').unlink(missing_ok=True)
                    try:
                        tune=read(root/f"evaluation_{job['name']}.json")
                        subprocess.run([sys.executable,'-u','scripts/evaluate_showdown_publication.py','--run-dir',str(run),'--iteration',str(job['iteration']),'--games',str(GAMES),'--trajectory-batch-size',str(tune.get('trajectory_batch',8192)),'--inference-rows',str(tune.get('inference_rows',65536))],cwd=ROOT,check=True)
                    finally:
                        if had_pause:(run/'PAUSE').touch()
                atomic_json(state,dict(stage='complete',jobs=jobs,games_per_seat=GAMES,updated_unix=time.time()))
            except Exception as error:
                atomic_json(state,dict(stage='error',error=repr(error),updated_unix=time.time()))
                print('Precision backfill failed; retaining shards and resuming training: '+repr(error),flush=True)
            finally:
                (root/'PAUSE').unlink(missing_ok=True)
        # Unique session avoids racing the old tmux shell's final cleanup.
        command=f'cd {ROOT} && '+shlex.join([sys.executable,'-u','scripts/run_showdown_rotation.py','--root',str(root),'--visit-minutes','60'])+f' >>{root}/rotation.log 2>&1'
        subprocess.run(['tmux','new-session','-d','-s','showdown_45_after_precision',command],check=True)
        print('Precision worker finished; hourly fork rotation resumed',flush=True)
if __name__=='__main__':main()
