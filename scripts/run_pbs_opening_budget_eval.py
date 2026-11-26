"""Freeze a completed A round; share one opening solve across evaluation budgets.

The PAUSE marker is set explicitly before launch. Wait for the existing learner
to checkpoint/exit, take its GPU lock, evaluate, then resume that exact learner.
No training recipe, replay or optimizer changes are made by this diagnostic.
"""
import os,sys,json,time,shutil,hashlib,subprocess,argparse,traceback,gc
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(a):
    import fcntl
    from scripts.run_pbs30 import atomic_json
    train=Path(a.training);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    pause=train/'PAUSE';assert pause.exists(),'Request safe pause before launching'
    (train/'opening_diagnostic_path.txt').write_text(str(out))
    def log(**kw):
        event={**kw,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    config=json.loads((train/'config.json').read_text())
    assert config['arm']=='A'
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a')
    log(kind='waiting_for_training_checkpoint',training=str(train))
    while True:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:time.sleep(10)
    status=json.loads((train/'status.json').read_text())
    assert status['kind']=='paused',status
    resume=[sys.executable,'scripts/launch_pbs_depth_learning.py','--out',str(train),'--arm','A',
        '--opponent',config['opponent'],'--coefficients',config['coefficients']]
    try:
        import torch
        from scripts.pbs55_runtime import game55,Opponent55
        from scripts.pbs_representation import make_model
        from scripts.pbs_broad_avg import BroadSearch
        from scripts.pbs_broad_eval import evaluate_broad
        from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
        from scripts.pbs_budget_precision import summarize_pools
        torch.set_num_threads(1);torch.manual_seed(8111117)
        torch.set_float32_matmul_precision('high');torch.use_deterministic_algorithms(True)
        summary=json.loads((train/'summary.json').read_text());r=summary['active']['round']
        frozen=out/'frozen_model.pt';manifest_file=out/'manifest.json'
        if not manifest_file.exists():
            source=train/f'model_slot{r%64:02d}.pt';shutil.copy2(source,frozen)
            manifest=dict(round=r,source=str(source),sha256=sha(frozen),budgets=a.budgets,
                games_per_seat=a.games,seed=a.seed,later_updates=1024,deep_updates=512,refresh=4,
                config=config,training_resume='unchanged automatically after diagnostic',
                metric='fixed hybrid74k matches; not exploitability',
                source_sha256={p:sha(p) for p in [__file__,'scripts/pbs_broad_eval.py','scripts/pbs_broad_avg.py']})
            atomic_json(manifest_file,manifest)
        manifest=json.loads(manifest_file.read_text());assert sha(frozen)==manifest['sha256']
        assert manifest['budgets']==a.budgets and manifest['games_per_seat']==a.games and manifest['seed']==a.seed
        state=torch.load(frozen,map_location='cpu',weights_only=False);assert state['round']==manifest['round']
        d,t,c=game55('cuda');net=make_model(d,t,c,state['model_config'],state['model']).eval();del state
        op=Opponent55(path=config['opponent'])
        coeff=json.loads(Path(config['coefficients']).read_text());coeff=coeff.get('coefficients',coeff)
        def engine(max_updates):return BroadSearch(d,t,net,refresh=4,batches=(8,16,128),adaptive=True,
            opening_updates=max_updates,deep_updates=512,chunk=16384)
        def clean(e):e.clear();gc.collect();torch.cuda.empty_cache()
        if not (out/'gpu_gate.json').exists():
            log(kind='validating_shared_opening',round=manifest['round'])
            small=[8,16];e=engine(16)
            shared=evaluate_broad(e,[op,op],4,lambda **kw:None,updates=32,seed=81111913,
                controls=False,opening_budgets=small,paired_opponents=True);clean(e);del e
            diffs=[]
            for u,row in zip(small,shared['comparisons']):
                e=engine(16)
                separate=evaluate_broad(e,op,4,lambda **kw:None,updates=32,seed=81111913,
                    controls=False,opening_budgets=[u]);clean(e);del e
                diff=float((torch.tensor(row['scores'])-torch.tensor(separate['scores'])).abs().max())
                assert diff<2e-5,(u,diff)
                diffs.append(diff)
            atomic_json(out/'gpu_gate.json',dict(passed=True,max_score_difference=diffs,budgets=small))
            log(kind='gpu_gate_passed',max_score_difference=diffs)
        if not (out/'shared_pool.json').exists():
            e=engine(max(a.budgets));sampler=HybridRolloutControls(op,t,counts=(1024,),
                seed=a.seed+500000003,action_chunk=128,inference_rows=131072)
            log(kind='evaluation_start',round=manifest['round'],budgets=a.budgets,games_per_seat=a.games)
            result=evaluate_broad(e,[op]*len(a.budgets),a.games,log,updates=1024,seed=a.seed,
                coefficients=[coeff]*len(a.budgets),extra_controls=sampler,
                opening_budgets=a.budgets,paired_opponents=True)
            atomic_json(out/'shared_pool.json',result);clean(e);del e,sampler
        result=json.loads((out/'shared_pool.json').read_text());records={}
        for budget,row in zip(a.budgets,result['comparisons']):
            # The generic paired statistics calls the compared budget 'updates'.
            # Here that field means OPENING updates; later budgets remain fixed.
            records[budget]=[{**row,'updates':budget,'seed':a.seed,'games_per_seat':a.games,
                'seconds':result['seconds'],'opening_seconds':result['opening_seconds'],
                'solve_seconds':result['solve_seconds'],'search_queries':result['search_queries']}]
        report=summarize_pools(records,coeff)
        report.update(complete=True,manifest=manifest,shared_seconds=result['seconds'],
            opening_seconds=result['opening_seconds'],budget_axis='opening updates only',
            note='Times are shared-job totals, not separate costs for each arm.')
        atomic_json(out/'results.json',report);log(kind='complete',result=report)
    except Exception:
        log(kind='failed',error=traceback.format_exc());raise
    finally:
        # This marker belongs to the finite diagnostic; no artifact is removed.
        pause.unlink(missing_ok=True)
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
        with (train/'supervisor.log').open('ab') as f:
            child=subprocess.Popen(resume,stdout=f,stderr=f,start_new_session=True)
        atomic_json(out/'resume.json',dict(pid=child.pid,command=resume,
            utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--training',default='artifacts/pbs_depth_A_20261111')
    p.add_argument('--out',default='artifacts/pbs_opening_budget_20261111')
    p.add_argument('--budgets',nargs='+',type=int,default=[512,2048,4096])
    p.add_argument('--games',type=int,default=256);p.add_argument('--seed',type=int,default=91111919)
    main(p.parse_args())
