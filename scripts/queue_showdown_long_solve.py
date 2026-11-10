"""VM-local follow-up: extend final solves with unchanged values, then cross-evaluate."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.showdown_four_meta_core import read_json,write_json

def announce(root,stage,**kw):
    write_json(root/'long_solve_queue.json',dict(stage=stage,updated_unix=time.time(),**kw))

def extend(source,output,seat,config):
    from scripts.run_showdown_four_meta import solve,evaluate,optimized_replay
    count=config['max_meta'];name=f'p{seat+1}_{count:02d}'
    original=read_json(source/'solves'/name/'complete.json')
    assert original['iteration']==2000
    run=output/'solves'/name;run.mkdir(parents=True,exist_ok=True)
    write_json(run/'storage_pins.json',dict(policies=['policy_04000','policy_08000']))
    destination=run/'checkpoint.pt.zst'
    if not destination.exists() and not read_json(run/'complete.json'):
        # Copy the resumable state, including averages and RNG; never mutate it.
        checkpoint=source/'solves'/name/'checkpoint.pt.zst'
        assert checkpoint.is_file()
        temp=destination.with_suffix('.copy.tmp');shutil.copyfile(checkpoint,temp);temp.replace(destination)
    provenance=output/f'provenance_p{seat+1}.json'
    expected=dict(source=original,updates=8000,deals=config['deals'])
    if provenance.exists():assert read_json(provenance)==expected
    else:write_json(provenance,expected)
    announce(source,'solving',seat=seat,output=str(output),updates=8000)
    deadline=float('inf')
    if not solve(output,name,seat,[Path(p) for p in original['columns']],config,deadline):return False
    candidates={2000:Path(original['policy']),4000:run/'policy_04000',8000:run/'policy_08000'}
    for updates,policy in candidates.items():
        announce(source,'evaluating',seat=seat,updates=updates,output=str(output))
        if not evaluate(output,f'p{seat+1}_u{updates}_own_d1',policy,seat,config,deadline):return False
        for i in range(count+1):
            attack=read_json(source/'solves'/f'attack_p{seat+1}_{i:02d}'/'complete.json')
            assert attack.get('fixed_policy')
            if not optimized_replay(output,f'p{seat+1}_u{updates}_saved{i:02d}',policy,
                    Path(attack['policy']),seat,config,deadline,
                    oracle_policy_path=Path(attack['fixed_policy'])):return False
    return True

def work(source):
    import torch
    torch.set_num_threads(1)
    output=source/'long_solve';output.mkdir(exist_ok=True)
    # These aliases reuse immutable data; no new continuation columns are built.
    baseline=output/'baseline'
    if not baseline.exists():baseline.symlink_to(source/'baseline',target_is_directory=True)
    config=read_json(source/'config.json')
    assert config['updates']==2000 and config['deals']==32768
    config.update(updates=8000,snapshot_every=4000,eval_games=1048576)
    write_json(output/'config.json',config)
    for seat in (0,1):
        if not extend(source,output,seat,config):
            announce(source,'blocked',detail=read_json(output/'status.json'),output=str(output));return
    write_json(output/'status.json',dict(stage='complete',updated_unix=time.time()))
    announce(source,'complete',output=str(output))

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--launch',action='store_true');a=p.parse_args()
    source=a.root.resolve();neural=source.parent/'showdown_rank6_rotation_20261028'
    if a.launch:
        session='showdown_long_solve'
        assert subprocess.run(['tmux','has-session','-t','='+session],capture_output=True).returncode!=0
        command=shlex.join([sys.executable,'-u',str(Path(__file__).resolve()),'--root',str(source)])
        command+=' >>'+shlex.quote(str(source/'long_solve_queue.log'))+' 2>&1'
        subprocess.run(['tmux','new-session','-d','-s',session,command],cwd=REPO,check=True)
        print('Follow-up queued on VM:',session);return
    with (source/'long_solve_queue.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if read_json(source/'long_solve_queue.json').get('stage')=='complete':return
        announce(source,'waiting_for_meta_completion',updates=8000,eval_games=1048576)
        while True:
            if (source/'PAUSE_ROTATION').exists() or (source/'PAUSE_LONG_SOLVE').exists():
                announce(source,'paused');return
            stage=read_json(source/'status.json').get('stage')
            if stage=='complete':break
            announce(source,'waiting_for_meta_completion',meta_stage=stage,updates=8000,eval_games=1048576)
            time.sleep(30)
        # Wait for the existing coordinator to release ownership before loading GPU data.
        with (source/'rotation_owner.lock').open('a') as rotation:
            fcntl.flock(rotation,fcntl.LOCK_EX)
        # Same explicitly approved, verified lossless intermediate archiving.
        # It preserves all final policies/checkpoints needed by this follow-up.
        subprocess.run([sys.executable,str(REPO/'scripts/compress_completed_meta_intermediates.py')],check=True)
        with (source/'rotation_owner.lock').open('a') as rotation, (source/'owner.lock').open('a') as inner, (neural/'owner.lock').open('a') as gpu:
            for lock in (rotation,inner,gpu):fcntl.flock(lock,fcntl.LOCK_EX)
            if (source/'PAUSE_ROTATION').exists() or (source/'PAUSE_LONG_SOLVE').exists():
                announce(source,'paused');return
            assert read_json(source/'status.json')['stage']=='complete'
            try:work(source)
            except Exception as error:
                announce(source,'error',error=repr(error));raise

if __name__=='__main__':main()
