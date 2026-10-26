"""Rho: two learned P2 decisions, frozen S suffix, reusable growing P1 menu."""
import argparse
import fcntl
import hashlib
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
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('artifacts/cfr69_rho_meta_20261026'))
    ap.add_argument('--stop-after',type=int,default=999);a=ap.parse_args()
    root=a.root;root.mkdir(parents=True,exist_ok=True)
    lock=(root/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    frozen=json.loads((root/'frozen_s.json').read_text())
    if not (root/'checks.json').exists() or not (root/'smoke_passed.json').exists():raise ValueError('Rho checks must pass before production')
    suffix=frozen['suffix'];seed=Path(frozen['p2_tables'])
    b='artifacts/cfr69_opening_rollout_bench_20261020/base_policy'
    j='artifacts/cfr69_opening_rollout_bench_20261020/j_policy'
    mroot=Path('artifacts/cfr69_nested_meta_20261021')
    m02=mroot/'solve_m02/snapshot_01000';m10=mroot/'solve_m10/snapshot_06000'
    config=dict(series='rho',frozen_s=frozen['snapshot'],suffix=suffix,initial_menu=['B','J','S1','CALL','D1(S)'],
        updates=2000,batch=32768,schedule='2x1000,3x1000',reps=16,workers=8,root_batch=32,
        snapshot_every=500,games=65536,curve_games=16384,diagnostic_games=65536,
        baseline='Complete hybrid snapshot 13500',cutoff='After four claims; P2 follows frozen S2',
        diagnostic='Optimized P1 early play + own frozen full D1',stop_after=a.stop_after,
        r06_reference=dict(p2_win=.478048,p2_win_ci95=[.474680,.481417],games=65536))
    if (root/'config.json').exists():
        if json.loads((root/'config.json').read_text())!=config:raise ValueError('Run configuration changed')
    else:save_json(root/'config.json',config)
    state={}
    def run(stage,meta,script,arguments,progress=None,free_gib=3):
        if (root/'STOP_AFTER_STAGE').exists():raise InterruptedError('Stopped at stage boundary')
        started=time.time()
        state.update(status='running',stage=stage,meta=meta,started=started,updated=started,
            progress=str(progress) if progress else None,pid=os.getpid(),menu_options=5+max(0,meta-1))
        while shutil.disk_usage(root).free/2**30<free_gib:
            state.update(status='waiting_for_disk',updated=time.time(),required_free_gib=free_gib,
                error=f'Need {free_gib} GiB free before {stage}; no files deleted')
            save_json(root/'status.json',state)
            if (root/'STOP_AFTER_STAGE').exists():raise InterruptedError('Stopped while awaiting storage')
            time.sleep(10)
        state.update(status='running',started=time.time(),updated=time.time(),error=None)
        save_json(root/'status.json',state)
        cmd=[sys.executable,'-u','scripts/'+script]+list(map(str,arguments))
        with (root/'events.jsonl').open('a') as f:f.write(json.dumps(state|{'command':cmd})+'\n')
        print(' '.join(cmd),flush=True)
        env=os.environ.copy();env.update(PYTHON=sys.executable,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with (root/f'{meta:02d}_{stage}.log').open('a') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
        with (root/'events.jsonl').open('a') as f:f.write(json.dumps(dict(stage=stage,meta=meta,status='complete',seconds=time.time()-state['started']))+'\n')
    def column(name,meta,snapshot=None,opponent=None):
        out=root/name
        if (out/'metrics.json').exists() and (out/'column/complete.json').exists():return
        cmd=['--output',out,'--blueprint',suffix,'--opponent','d1' if snapshot else 'b',
             '--count',864501,'--workers',8,'--root-batch',32,'--fetch-batch',512,'--reps',16,
             '--mode','cached','--draw','gpu','--compact-output','--seed',20268000+meta]
        if snapshot:cmd+=['--snapshot',snapshot]
        else:cmd+=['--opponent-policy',opponent,'--dedup']
        run(name,meta,'benchmark_cfr69_p2_four_claim.py',cmd,out/'progress.json',free_gib=3 if snapshot else 6)
    def evaluate(meta,snapshot,out,games,early=None,only=None):
        expected=['optimized_early_D1'] if early else (only.split(',') if only else ['B','J','M02','M10','D1'])
        saved=json.loads((out/'metrics.json').read_text()) if (out/'metrics.json').exists() else {}
        if all(saved.get(k,{}).get('games',0)>=games for k in expected):return
        cmd=['--blueprint',suffix,'--b-policy',b,'--j-policy',j,'--snapshot',snapshot,
            '--output',out,'--m02',m02,'--latest-m',m10,'--games',games,'--batch',4096,'--seed',20269000+meta]
        if early:cmd+=['--early',early]
        if only:cmd+=['--only',only]
        run('optimized_replay' if early else 'evaluation_'+out.name,meta,'evaluate_cfr69_r.py',cmd,out/'progress.json',free_gib=.5)
    def diagnostic(meta,snapshot,column_path,out):
        if not (out/'optimization.json').exists():
            run('optimized_early',meta,'optimize_cfr69_r_early.py',
                ['--blueprint',suffix,'--snapshot',snapshot,'--column',column_path,'--output',out],out/'progress.json',free_gib=.5)
        evaluate(meta,snapshot,out,65536,early=out/'early_policy.npz')
    try:
        # First answer the frozen S vs optimized-own-D1 question; reuse its column.
        column('column_d1_s',0,snapshot=seed)
        diagnostic(0,seed,root/'column_d1_s/column',root/'evaluation_s/optimized_early_d1')
        evaluate(0,seed,root/'evaluation_s',65536)
        for name,path in [('b',b),('j',j),('s',suffix)]:column('column_'+name,0,opponent=path)
        for meta in range(1,a.stop_after+1):
            solve=root/f'solve_rho{meta:02d}';final=solve/'snapshot_02000'
            menu=dict(suffix_blobs_sha256=frozen['hashes'][str(Path(suffix)/'blobs.npz')],
                dense=[dict(name=name.upper() if name!='s' else 'S1',path=str(root/f'column_{name}/column')) for name in ('b','j','s')],
                responders=[dict(name='D1(S)',path=str(root/'column_d1_s/column'))]+
                    [dict(name=f'D1(rho{i:02d})',path=str(root/f'column_d1_rho{i:02d}/column')) for i in range(1,meta)])
            menu_path=root/f'menu_rho{meta:02d}.json';save_json(menu_path,menu)
            if not (solve/'complete.json').exists():
                # Allow both atomic checkpoint copies plus four policy exports.
                # Existing rolling checkpoint bytes already count as used disk.
                checkpoint=root/'rolling_checkpoint.pt'
                old_gib=checkpoint.stat().st_size/2**30 if checkpoint.exists() else 0.
                checkpoint_gib=(864501*126*(4+len(menu['responders']))*4)/2**30+1.0
                required_gib=max(4.,2*checkpoint_gib+2.3-old_gib)
                run('cfr',meta,'run_cfr69_r_solve.py',['--root',root,'--meta',meta,'--blueprint',suffix,
                    '--updates',2000,'--series-tag','rho','--menu-manifest',menu_path],solve/'progress.json',free_gib=required_gib)
            ev=root/f'evaluation_rho{meta:02d}'
            evaluate(meta,final,ev,65536)
            for snap in sorted(solve.glob('snapshot_*')):
                if snap!=final:evaluate(meta,snap,ev/'curve'/snap.name,16384,only='D1')
            column(f'column_d1_rho{meta:02d}',meta,snapshot=final)
            diagnostic(meta,final,root/f'column_d1_rho{meta:02d}/column',ev/'optimized_early_d1')
        state.update(status='complete',updated=time.time());save_json(root/'status.json',state)
    except BaseException as exc:
        state.update(status='paused' if isinstance(exc,InterruptedError) else 'failed',error=str(exc),updated=time.time())
        save_json(root/'status.json',state);raise


if __name__=='__main__':main()
