"""Continuous R-series runner. Each stage is durable and independently resumable."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cfr69_four_storage import save_json


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='artifacts/cfr69_r_meta_20261024')
    ap.add_argument('--stop-after',type=int,default=999);ap.add_argument('--updates',type=int,default=2000)
    args=ap.parse_args();root=Path(args.root);root.mkdir(parents=True,exist_ok=True)
    lock=(root/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    blueprint='artifacts/cfr69_opening_rollout_bench_20261020/base_policy'
    j='artifacts/cfr69_opening_rollout_bench_20261020/j_policy'
    mroot=Path('artifacts/cfr69_nested_meta_20261021')
    m02=str(mroot/'solve_m02/snapshot_01000')
    latest=str(mroot/'solve_m10/snapshot_06000')
    for path in (Path(blueprint)/'blobs.npz',Path(j)/'blobs.npz',Path(m02)/'opening.npy',Path(latest)/'opening.npy'):
        if not path.exists():raise FileNotFoundError(path)
    config=dict(series='R',started=time.time(),blueprint=blueprint,j=j,m02=m02,latest_m=latest,
                initial_menu=['B','CALL'],updates=args.updates,batch=32768,schedule='2x1000,3x1000',
                reps=16,workers=8,root_batch=32,games=16384,diagnostic_games=65536,
                snapshot_every=500,curve_games=4096,diagnostic='exact early optimization + frozen D1(R)',
                cutoff='after four claims; P2 B from its third decision',stop_after=args.stop_after)
    if not (root/'config.json').exists():save_json(root/'config.json',config)
    state={}
    def run(stage,meta,script,arguments,progress=None):
        if (root/'STOP_AFTER_STAGE').exists():raise RuntimeError('User stop marker: paused at stage boundary')
        free=shutil.disk_usage(root).free
        if free<6*2**30:raise RuntimeError('Paused: fewer than 6 GiB free; no artifacts deleted')
        state.update(status='running',stage=stage,meta=meta,started=time.time(),updated=time.time(),
                     progress=str(progress) if progress else None,pid=os.getpid(),free_gib=free/2**30)
        save_json(root/'status.json',state)
        cmd=[sys.executable,'-u','scripts/'+script]+list(map(str,arguments))
        with (root/'events.jsonl').open('a') as f:f.write(json.dumps(state|{'command':cmd})+'\n')
        print(' '.join(cmd),flush=True)
        with (root/f'{meta:02d}_{stage}.log').open('a') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        with (root/'events.jsonl').open('a') as f:f.write(json.dumps(dict(stage=stage,meta=meta,status='complete',seconds=time.time()-state['started']))+'\n')
    def column(meta,snapshot=None):
        name='column_b' if snapshot is None else f'column_d1_r{meta:02d}'
        path=root/name
        if (path/'metrics.json').exists() and (path/'column/complete.json').exists():return
        arguments=['--output',path,'--opponent','b' if snapshot is None else 'd1',
                   '--count',864501,'--workers',8,'--root-batch',32,'--fetch-batch',512,
                   '--reps',16,'--mode','cached','--draw','gpu','--compact-output','--seed',20264000+meta]
        if snapshot:arguments+=['--snapshot',snapshot]
        else:arguments+=['--dedup']  # Match the measured B-column inference path.
        run(name,meta,'benchmark_cfr69_p2_four_claim.py',arguments,path/'progress.json')
    def evaluate(meta,snapshot,out,games,early=None,only=None):
        expected=['optimized_early_D1'] if early else (only.split(',') if only else ['B','J','M02','M10','D1'])
        saved=json.loads((out/'metrics.json').read_text()) if (out/'metrics.json').exists() else {}
        if all(saved.get(key,{}).get('games',0)>=games for key in expected):return
        cmd=['--blueprint',blueprint,'--j-policy',j,'--snapshot',snapshot,'--output',out,
             '--m02',m02,'--latest-m',latest,'--games',games,'--batch',2048,'--seed',20265000+meta]
        if early:cmd+=['--early',early]
        if only:cmd+=['--only',only]
        run('optimized_replay' if early else 'evaluation_'+out.name,meta,'evaluate_cfr69_r.py',cmd,out/'progress.json')
    try:
        # Matched supporting baseline; not an optimized-early exploitability claim.
        evaluate(0,Path('artifacts/cfr69_r_checks_20261024/b_equivalent'),root/'evaluation_b',16384)
        column(0)
        for meta in range(1,args.stop_after+1):
            solve=root/f'solve_r{meta:02d}';final=solve/f'snapshot_{args.updates:05d}'
            if not (solve/'complete.json').exists():
                run('cfr',meta,'run_cfr69_r_solve.py',['--root',root,'--meta',meta,'--blueprint',blueprint,'--updates',args.updates],solve/'progress.json')
            evaluation=root/f'evaluation_r{meta:02d}'
            evaluate(meta,final,evaluation,16384)
            for snapshot in sorted(solve.glob('snapshot_*')):
                if snapshot==final:continue
                evaluate(meta,snapshot,evaluation/'curve'/snapshot.name,4096,only='D1')
            column(meta,final)
            optimized=evaluation/'optimized_early_d1'
            if not (optimized/'optimization.json').exists():
                run('optimized_early',meta,'optimize_cfr69_r_early.py',
                    ['--blueprint',blueprint,'--snapshot',final,'--column',root/f'column_d1_r{meta:02d}/column','--output',optimized],optimized/'progress.json')
            evaluate(meta,final,optimized,65536,early=optimized/'early_policy.npz')
        state.update(status='complete',updated=time.time());save_json(root/'status.json',state)
    except BaseException as exc:
        state.update(status='failed',error=str(exc),updated=time.time());save_json(root/'status.json',state)
        raise


if __name__=='__main__':main()
