"""Extend existing meta evaluations, preserving their saved sample streams."""
import fcntl,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_showdown_four_meta import evaluate,optimized_replay,status
from scripts.showdown_four_meta_core import read_json,write_json
import torch

root=ROOT/'artifacts/showdown_2v5_meta_20261031'
with (root/'owner.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config=read_json(root/'config.json');config['eval_games']=1048576
    write_json(root/'config.json',config)
    # Pause rotation remains set; clearing the worker marker lets only this
    # explicitly owned evaluation process run. The coordinator is stopped.
    (root/'PAUSE').unlink(missing_ok=True)
    torch.set_num_threads(1)
    for p in sorted((root/'evaluations').glob('*/summary.json')):
        r=read_json(p);name=p.parent.name;t=time.perf_counter()
        if name.startswith('attack_'):
            optimized_replay(root,name,r['policy'],r['attacker'],r['target'],config,float('inf'))
        else:evaluate(root,name,r['policy'],r['target'],config,float('inf'))
        print(json.dumps(dict(name=name,seconds=time.perf_counter()-t,result=read_json(p))),flush=True)
    status(root,'paused',reason='Million-game rescoring complete; CFR optimization underway')
