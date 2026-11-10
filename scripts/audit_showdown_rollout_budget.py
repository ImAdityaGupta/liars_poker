"""Independent-rollout audit of sample/CFR budgets at saved pilot roots."""
import argparse
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from scripts.showdown_four_meta_core import Game,load,D1Oracle,write_json,read_json
from scripts.showdown_rollout_resolver import menu_values,solve_menu,worst_value


@torch.no_grad()
def run(a):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    config=read_json(a.output/'policy_config.json');g=Game(load(config['baseline']))
    oracle=D1Oracle(g.policy,1-config['seat'],public_batch=1024,child_batch=4096)
    result=[]
    for path in sorted(a.output.glob('benchmark_*.pt')):
        key=tuple(map(int,path.stem.split('_')[1:]));saved=torch.load(path,map_location=g.device,weights_only=True)
        for reps in (2,8):
            start=time.perf_counter()
            values=saved['train'] if reps==2 else menu_values(g,oracle,key,reps,config['seed'],trajectory_batch=config['trajectory_batch'])[0]
            value_seconds=time.perf_counter()-start
            start=time.perf_counter();_,snapshots,audits=solve_menu(values,saved['joint'],saved['reference'],500,checkpoints=(20,100,500),return_audits=True)
            solve_seconds=time.perf_counter()-start
            for update,p in snapshots.items():
                row=dict(history=list(key),reps=reps,updates=update,value_seconds=value_seconds,
                         solve_500_seconds=solve_seconds,**audits[update])
                reference_value=worst_value(saved['heldout'],saved['joint'],saved['reference'])
                row['heldout_gain']={str(m):float(worst_value(saved['heldout'],saved['joint'],(1-m)*saved['reference']+m*p)-reference_value)/2 for m in (.25,1.)}
                result.append(row)
        write_json(a.output/'budget_audit.json',result)
        print(result[-1],flush=True)
    print('Budget audit complete',flush=True)


if __name__=='__main__':
    import fcntl
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    with (a.root/'rotation_owner.lock').open('a') as l1,(a.root/'owner.lock').open('a') as l2,(a.root.parent/'showdown_rank6_rotation_20261028/owner.lock').open('a') as l3:
        for lock in (l1,l2,l3):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)
