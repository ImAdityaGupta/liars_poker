"""Finite frozen-network evaluation at4096 updates for every local solve."""
import os,sys,json,time,hashlib,argparse,traceback,gc
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def assert_all_budgets(search):
    for last in range(-1,search.t.shape[-1]):
        assert search.budget(last,4096)==4096,('Unexpected search cap',last,search.budget(last,4096))


def main(a):
    import fcntl
    from scripts.run_pbs30 import atomic_json
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);after=Path(a.after)
    def log(**kw):
        e={**kw,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        atomic_json(out/'status.json',e)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(e)+'\n')
        print(json.dumps(e),flush=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    try:
        import torch
        from scripts.pbs55_runtime import game55,Opponent55
        from scripts.pbs_representation import make_model
        from scripts.pbs_broad_avg import BroadSearch
        from scripts.pbs_broad_eval import evaluate_broad
        from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
        from scripts.pbs_budget_precision import summarize_pools
        from scripts.pbs_paired_statistics import paired_difference
        source=json.loads((after/'manifest.json').read_text())
        previous=json.loads((after/'shared_pool.json').read_text());assert previous['complete']
        frozen=after/'frozen_model.pt'
        digest=hashlib.sha256(frozen.read_bytes()).hexdigest();assert digest==source['sha256']
        cfg=source['config'];seed=source['seed'];games=source['games_per_seat']
        manifest=dict(source_manifest=str(after/'manifest.json'),sha256=digest,round=source['round'],
            seed=seed,games_per_seat=games,opening_updates=4096,later_updates=4096,deep_updates=4096,
            refresh=4,opponent=cfg['opponent'],metric='fixed hybrid74k matches; not exploitability',
            source_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                [__file__,'scripts/pbs_broad_avg.py','scripts/pbs_broad_eval.py']})
        atomic_json(out/'manifest.json',manifest)
        torch.set_num_threads(1);torch.manual_seed(8111117);torch.set_float32_matmul_precision('high')
        torch.use_deterministic_algorithms(True)
        state=torch.load(frozen,map_location='cpu',weights_only=False);assert state['round']==source['round']
        d,t,c=game55('cuda');net=make_model(d,t,c,state['model_config'],state['model']).eval();del state
        op=Opponent55(path=cfg['opponent'])
        co=json.loads(Path(cfg['coefficients']).read_text());co=co.get('coefficients',co)
        if not (out/'pool.json').exists():
            engine=BroadSearch(d,t,net,refresh=4,batches=(8,16,128),adaptive=True,
                opening_updates=4096,deep_updates=4096,chunk=16384)
            assert_all_budgets(engine)
            sampler=HybridRolloutControls(op,t,counts=(1024,),seed=seed+500000003,
                action_chunk=128,inference_rows=131072)
            log(kind='evaluation_start',round=source['round'],updates=4096,games_per_seat=games)
            def partial(record):
                # Independent fixed prefix of trajectory IDs in each seat.
                row={**record,'updates':4096,'seed':seed,'opponent':op.tag,
                    'games_per_seat':record['completed_per_seat']}
                summary=summarize_pools({4096:[row]},co)['evaluations'][0]
                atomic_json(out/'partial.json',dict(evaluation=summary,complete=False))
            result=evaluate_broad(engine,op,games,log,updates=4096,seed=seed,coefficients=co,
                extra_controls=sampler,opening_budgets=[4096],cohort_size=128,cohort_callback=partial)
            atomic_json(out/'pool.json',result);engine.clear();del engine,sampler;gc.collect();torch.cuda.empty_cache()
        result=json.loads((out/'pool.json').read_text())
        assert result['seed']==seed and result['games_per_seat']==games
        estimate=summarize_pools({4096:[result]},co)['evaluations'][0]
        pairs=[]
        for prior in previous['comparisons']:
            budget=prior['opening_updates']
            baseline={**prior,'updates':budget,'seed':seed,'games_per_seat':games}
            pair=paired_difference(result,baseline,co)
            pair.update(candidate_label='4096 throughout',baseline_label=f'{budget} opening; original later budgets',
                baseline_opening_updates=budget)
            pairs.append(pair)
        report=dict(complete=True,manifest=manifest,evaluation=estimate,paired=pairs)
        atomic_json(out/'results.json',report);log(kind='complete',result=report)
    except Exception:
        log(kind='failed',error=traceback.format_exc());raise
    finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--after',required=True);p.add_argument('--out',required=True)
    main(p.parse_args())
