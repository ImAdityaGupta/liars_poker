"""Restart the prepared forks after correcting their first publication boundary."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

repo=Path('/root/liars_poker')
sys.path.insert(0,str(repo))
from scripts.run_showdown_rotation import next_boundary
from liars_poker.eval.neural_snapshot_queue import atomic_json
from scripts import run_cfr_plus_69_sparse_adaptive as trainer_script
from scripts.showdown_fit_schedule import permitted_resume_changes

root=repo/'artifacts/showdown_rank6_hybrid45_20261031'
with (root/'owner.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert json.loads((root/'rotation.json').read_text())['stage']=='all_allocations_failed'
    for name in ('4v5-control','4v5-lower-lr','4v5-more-regret'):
        run=root/name
        config_path=repo/f'configs/neural_cfr_plus/showdown_rank6_{name}.json'
        config=json.loads(config_path.read_text())
        if config.pop('q_fit_tracks_edge_schedule',False):
            config.pop('q_fit_iterations',None)
        atomic_json(config_path,config)
        captured={}
        trainer_script.run=lambda args:captured.update(trainer_script.experiment_settings(args))
        sys.argv=['validate','--run-dir',str(run),'--config',str(config_path)]
        trainer_script.main()
        old=json.loads((run/'manifest.json').read_text())['settings']
        different={k for k in old.keys()|captured.keys() if old.get(k)!=captured.get(k)}
        assert not different-permitted_resume_changes(run,captured)-{'snapshot_iterations','q_fit_iterations'}, different
        assert next_boundary(run)==38000, (name,next_boundary(run))
    atomic_json(root/'rotation.json',dict(stage='queue_changed',allocation='4v5-control',next_index=0,visit=0,updated_unix=time.time()))
    (root/'PAUSE').unlink(missing_ok=True)
cmd=f'cd {repo} && {sys.executable} -u scripts/run_showdown_rotation.py --root {root} --visit-minutes 60 >>{root}/rotation.log 2>&1'
subprocess.run(['tmux','new-session','-d','-s','showdown_hybrid45',cmd],check=True)
print('Restarted prepared forks at publication boundary 38000')
