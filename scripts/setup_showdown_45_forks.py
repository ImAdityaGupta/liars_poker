"""Matched checkpoint branches, with existing queue/monitor infrastructure."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
REPO=Path('/root/liars_poker');ROOT=REPO/'artifacts/showdown_rank6_hybrid45_20261031'
sys.path.insert(0,str(REPO))
from liars_poker.eval.neural_snapshot_queue import atomic_json


def read(p):return json.loads(p.read_text())


def main():
    arms={'4v5-control':(.001,24),'4v5-lower-lr':(.0003,24),'4v5-more-regret':(.001,48)}
    with (ROOT/'owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert read(ROOT/'rotation.json')['stage']=='paused'
        source=ROOT/'4v5-hybrid';summary=read(source/'summary.json')
        assert summary.get('pending_snapshot') is None
        assert shutil.disk_usage(ROOT).free>35*2**30
        checkpoint=source/'latest_checkpoint.pt.zst'
        digest=hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest()
        common=read(source/'manifest.json');base=common['settings']
        assert base['regret_fixed_lr']==.001 and base['regret_train_steps']==24
        evidence=dict(source=str(source),iteration=summary['iteration'],sha256=digest,
                      measured_training_s=summary['measured_training_s'],created_unix=time.time(),arms={})
        for name,(lr,steps) in arms.items():
            run=ROOT/name;run.mkdir(exist_ok=True)
            assert not (run/'manifest.json').exists(),f'Branch already initialized: {name}'
            # Immutable initial compressed checkpoint shared by hard link; all
            # production checkpoint saves atomically replace their destination.
            os.link(checkpoint,run/checkpoint.name)
            for file in ('controller_state.json','summary.json'):
                shutil.copy2(source/file,run/file)
            manifest={**common,'forked_from':str(source),'fork_iteration':summary['iteration'],'fork_checkpoint_sha256':digest}
            atomic_json(run/'manifest.json',manifest)
            fit=dict(regret_fixed_lr=lr,regret_train_steps=steps,strategy_train_steps=base['strategy_train_steps'])
            atomic_json(run/'fit_recipe_transition.json',dict(applied=True,settings=fit,
                        previous={k:base[k] for k in fit},reason='User-authorized matched recipe fork',time=time.time()))
            config={**base,**fit,'snapshot_iterations':1000}
            if config.pop('q_fit_tracks_edge_schedule',False):
                config.pop('q_fit_iterations',None)
            atomic_json(REPO/f'configs/neural_cfr_plus/showdown_rank6_{name}.json',config)
            atomic_json(run/'publication_interval.json',{'iterations':1000})
            for filename in ('inference_tuning.json','warm_batch_tuning/selected.json'):
                if (source/filename).exists():
                    (run/filename).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/filename,run/filename)
            for stem in ('smoke_','tuning_'):
                source_dir=ROOT/(stem+'4v5-hybrid');dest=ROOT/(stem+name);dest.mkdir(exist_ok=True)
                filename='passed.json' if stem=='smoke_' else 'selected.json'
                shutil.copy2(source_dir/filename,dest/filename)
            shutil.copy2(ROOT/'evaluation_4v5-hybrid.json',ROOT/f'evaluation_{name}.json')
            evidence['arms'][name]=fit
        atomic_json(ROOT/'recipe_forks_20261102.json',evidence)
        old=read(ROOT/'active_allocations.json')
        atomic_json(ROOT/'active_allocations_before_recipe_forks.json',old)
        atomic_json(ROOT/'active_allocations.json',dict(allocations=list(arms),dispositions={
            '5v4-hybrid':'Parked at user request; matched 4v5 recipe comparison',
            '4v5-hybrid':'Frozen common checkpoint for three recipe branches'}))
        (ROOT/'5v4-hybrid/PAUSE').touch();(source/'PAUSE').touch()
        atomic_json(ROOT/'rotation.json',dict(stage='queue_changed',allocation='4v5-control',next_index=0,visit=0,updated_unix=time.time()))
        (ROOT/'PAUSE').unlink()
    subprocess.run(['tmux','kill-session','-t','=showdown_hybrid45_monitor'],check=False)
    jobs=[('showdown_hybrid45',['scripts/run_showdown_rotation.py','--root',str(ROOT),'--visit-minutes','60'],'rotation.log'),
          ('showdown_hybrid45_monitor',['scripts/monitor_showdown_rotation.py','--root',str(ROOT),'--port','18806','--visit-minutes','60','--games',*arms,'4v5-hybrid','5v4-hybrid'],'monitor.log')]
    for session,args,log in jobs:
        cmd='cd '+str(REPO)+' && '+shlex.join([sys.executable,'-u',*args])+' >>'+str(ROOT/log)+' 2>&1'
        subprocess.run(['tmux','new-session','-d','-s',session,cmd],check=True)
    print(json.dumps(evidence,indent=2))


if __name__=='__main__':main()
