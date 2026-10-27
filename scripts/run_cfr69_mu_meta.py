"""Mu: two P1 decisions, frozen S1 suffix, expanding full-D1 P2 menu."""
import argparse,fcntl,json,os,shutil,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_cfr69_nested_table_first import write_json
from scripts.cfr69_mu_schedule import solve_plan,final_snapshot

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('artifacts/cfr69_mu_meta_20261026'))
    ap.add_argument('--stop-after',type=int,default=999);a=ap.parse_args();root=a.root
    lock=(root/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (root/'smoke_passed.json').exists():raise ValueError('Mu pipeline smoke checks required')
    frozen=json.loads((root/'frozen_s.json').read_text());suffix=frozen['suffix'];seed=root/'seed_s'
    config=dict(series='mu',frozen_s=frozen,initial_menu=['B2','J2','S2','D1(S1)','CALL'],
        updates=2000,batch=32768,microbatch_schedule='2x1000,3x1000',snapshot_every=500,
        reps=16,workers=8,root_batch=32,fetch_batch=512,games=65536,curve_games=16384,
        diagnostic_games=65536,cutoff='After three claims; P1 follows S1 from its third decision',
        baseline='Complete hybrid P1 at 13500',diagnostic='Optimized P2 first reply + own frozen full D1')
    if (root/'config.json').exists() and json.loads((root/'config.json').read_text())!=config:raise ValueError('Mu settings changed')
    write_json(root/'config.json',config);state={}
    def run(stage,meta,script,args,progress=None,space=3):
        if (root/'STOP_AFTER_STAGE').exists():raise InterruptedError('Stopped at stage boundary')
        state.update(status='running',stage=stage,meta=meta,started=time.time(),updated=time.time(),
                     progress=str(progress) if progress else None,pid=os.getpid(),menu_options=5+max(0,meta-1),error=None)
        while shutil.disk_usage(root).free/2**30<space:
            state.update(status='waiting_for_disk',updated=time.time(),error=f'Need {space} GiB; no artifacts deleted')
            write_json(root/'status.json',state)
            if (root/'STOP_AFTER_STAGE').exists():raise InterruptedError('Stopped while awaiting disk')
            time.sleep(10)
        state.update(status='running',started=time.time(),error=None);write_json(root/'status.json',state)
        cmd=[sys.executable,'-u','scripts/'+script,*map(str,args)]
        with (root/'events.jsonl').open('a') as f:f.write(json.dumps(state|dict(command=cmd))+'\n')
        env=os.environ.copy();env.update(PYTHON=sys.executable,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with (root/f'{meta:02d}_{stage}.log').open('a') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
        with (root/'events.jsonl').open('a') as f:f.write(json.dumps(dict(stage=stage,meta=meta,status='complete',seconds=time.time()-state['started']))+'\n')
    def column(name,meta,snapshot=None,opponent=None,opponent_snapshot=None):
        out=root/name
        if (out/'metrics.json').exists():return
        cmd=['--output',out,'--blueprint',suffix,'--defender-seat',0,'--base-table',root/'table_metadata',
             '--count',52394,'--workers',8,'--root-batch',32,'--fetch-batch',512,'--reps',16,
             '--mode','cached','--draw','gpu','--resume-dense','--seed',20268200+meta,
             '--opponent','d1' if snapshot else 'b']
        if snapshot:cmd+=['--snapshot',snapshot]
        else:cmd+=['--opponent-policy',opponent,'--dedup']
        if opponent_snapshot:cmd+=['--opponent-snapshot',opponent_snapshot]
        run(name,meta,'benchmark_cfr69_p2_four_claim.py',cmd,out/'progress.json')
    def evaluate(meta,snapshot,out,games,only=None,early=None):
        names=['optimized_early_D1'] if early else (only.split(',') if only else ['B','J','S','D1'])
        saved=json.loads((out/'metrics.json').read_text()) if (out/'metrics.json').exists() else {}
        if all(saved.get(n,{}).get('games',0)>=games for n in names):return
        cmd=['--root',root,'--snapshot',snapshot,'--out',out,'--games',games,'--batch',4096]
        if only:cmd+=['--only',only]
        if early:cmd+=['--early',early]
        run('optimized_replay' if early else 'evaluate_'+out.name,meta,'evaluate_cfr69_mu.py',cmd,out/'progress.json',space=.5)
    def diagnostic(meta,snapshot,leaf,out):
        if not (out/'optimization.json').exists():
            run('optimized_early',meta,'optimize_cfr69_mu_early.py',
                ['--root',root,'--snapshot',snapshot,'--column',leaf,'--out',out],out/'progress.json',space=.5)
        evaluate(meta,snapshot,out,65536,early=out/'p2_first_optimized.npy')
    try:
        column('column_d1_s',0,snapshot=seed)
        diagnostic(0,seed,root/'column_d1_s/values.npy',root/'evaluation_s/optimized_early_d1')
        evaluate(0,seed,root/'evaluation_s',65536)
        for name,op,op_snapshot in [('b','artifacts/cfr69_opening_rollout_bench_20261020/base_policy',None),
                                   ('j','artifacts/cfr69_opening_rollout_bench_20261020/j_policy',None),
                                   ('s',suffix,frozen['p2_tables'])]:column('column_'+name,0,opponent=op,opponent_snapshot=op_snapshot)
        for meta in range(1,a.stop_after+1):
            tag=f'mu{meta:02d}';solve=root/f'solve_{tag}';plan=solve_plan(root,meta);final=final_snapshot(root,meta)
            plan_path=solve/'solve_plan.json'
            if plan_path.exists() and json.loads(plan_path.read_text())!=plan:
                raise ValueError(f'Pinned solve schedule changed for {tag}')
            if (solve/'progress.json').exists():
                prior=json.loads((solve/'progress.json').read_text())
                if prior.get('microbatch_schedule')!=plan['microbatch_schedule']:
                    raise ValueError(f'Existing solve schedule differs for {tag}; no historical policies overwritten')
            write_json(plan_path,plan)
            columns=[root/f'column_{n}/values.npy' for n in ('b','j','s','d1_s')]+[root/f'column_d1_mu{i:02d}/values.npy' for i in range(1,meta)]
            write_json(root/f'menu_{tag}.json',dict(columns=list(map(str,columns)),exact_call=True,frozen_s=frozen))
            if not (final/'complete.json').exists():
                # About 1.38 GiB per dense column, plus regrets, deltas and traversal buffers.
                needed_gpu_gib=len(columns)*52394*14160*2/2**30+6
                while needed_gpu_gib>29:
                    state.update(status='waiting_for_capacity',stage='cfr',meta=meta,pid=os.getpid(),
                        error=f'{needed_gpu_gib:.1f} GiB estimated; menu preserved, needs a larger-memory loading strategy',updated=time.time())
                    write_json(root/'status.json',state)
                    if (root/'STOP_AFTER_STAGE').exists():raise InterruptedError('Stopped at memory capacity gate')
                    time.sleep(10)
                cmd=['--blueprint',suffix,'--table',root/'table_metadata','--seed-prefix',seed,'--output',solve,
                     '--batch',plan['batch'],'--microbatch-schedule',plan['microbatch_schedule'],'--value-batch',500000,
                     '--seed',778,'--checkpoint-every',100,'--log-every',10,'--snapshot-every',500]
                for c in columns:cmd+=['--leaf-column',c]
                if (solve/'checkpoint.pt').exists():cmd+=['--resume']
                run('cfr',meta,'run_cfr69_nested_table_first.py',cmd,solve/'progress.json',space=4)
            evaluate(meta,final,root/f'evaluation_{tag}',65536)
            for snap in sorted(solve.glob('snapshot_*')):
                if snap!=final:evaluate(meta,snap,root/f'evaluation_{tag}/curve'/snap.name,16384,only='D1')
            column(f'column_d1_{tag}',meta,snapshot=final)
            diagnostic(meta,final,root/f'column_d1_{tag}/values.npy',root/f'evaluation_{tag}/optimized_early_d1')
        state.update(status='complete',updated=time.time());write_json(root/'status.json',state)
    except BaseException as exc:
        state.update(status='paused' if isinstance(exc,InterruptedError) else 'failed',error=str(exc),updated=time.time())
        write_json(root/'status.json',state);raise

if __name__=='__main__':main()
