"""Paused-network opening-depth comparison; complete, paired trajectory cohorts."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,json,time,math,gc,hashlib,argparse,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55,new_model,Opponent55
from scripts.pbs69_fast_eval import DispatchSearch
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_match_controls import summarize_controlled
from scripts.run_pbs30 import atomic_json


def main(a):
    import fcntl
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    main_folder=Path(a.main);assert (main_folder/'PAUSE').exists()
    assert json.loads((main_folder/'status.json').read_text())['kind']=='paused'
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1);torch.manual_seed(a.seed)
        torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
        checkpoint=main_folder/f'round{a.round:04d}.pt'
        z=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert z['round']==a.round and z['spec_hands']==246
        with checkpoint.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        config=dict(round=a.round,checkpoint=str(checkpoint),sha256=digest,games_per_seat=a.games,
            updates=512,cohort_size=a.cohort,seed=a.seed,opponent='showdown_5v5_74000',
            opening_depths=[2,4],later_depth=2,private_iterate_distribution='P(t)=t/sum(1..512)',
            stopping='fixed trajectory count, no time censoring; training stays paused',
            metric='fixed-opponent win rate, NOT exploitability',
            controls='round8 independent pilot coefficients reused unchanged')
        atomic_json(out/'config.json',config)
        coefficients=json.loads((main_folder/'control_pilot.json').read_text())['coefficients']
        report=dict(config=config,curves=[],paired=[],status={});started=time.perf_counter()
        current={};records={}
        def publish():
            atomic_json(out/'summary.json',report)
            atomic_json(main_folder/'depth_comparison.json',report)
        def log(**kw):
            event=dict(**current,**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            report['status']=event;publish()
            with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
            print(json.dumps(event),flush=True)
        d,t,c=game55('cuda');net=new_model(d,t,c);net.load_state_dict(z['model']);net.chunk=32768
        del z
        opponent=Opponent55()
        for depth in (2,4):
            current.clear();current.update(variant=f'depth{depth}_opening',opening_depth=depth,round=a.round)
            search=DispatchSearch(d,t,net,canonical_batch=8)
            label='Depth 2 throughout' if depth==2 else 'Depth 4 opening, then 2'
            variant_start=time.perf_counter()
            def cohort_done(r):
                stats=[summarize_controlled(r['scores'][s],r['controls'][s],coefficients[s]) for s in (0,1)]
                mean=sum(s['win_percent'] for s in stats)/2
                radius=98*math.sqrt(sum(s['standard_error']**2 for s in stats))
                point=dict(label=label,opening_depth=depth,n=r['completed_per_seat'],seats=stats,
                    balanced_win_percent=mean,balanced_ci95=[mean-radius,mean+radius],
                    seconds=r['seconds'],opening_seconds=r['opening_seconds'])
                report['curves'].append(point)
                atomic_json(out/f'depth{depth}_n{r["completed_per_seat"]:04d}.json',r)
                records[(depth,r['completed_per_seat'])]=r
                key=(2,r['completed_per_seat'])
                if depth==4 and key in records:
                    baseline=records[key];paired=[]
                    for s in (0,1):
                        values=np.asarray(r['scores'][s])+np.asarray(r['controls'][s])@np.asarray(coefficients[s])
                        base=np.asarray(baseline['scores'][s])+np.asarray(baseline['controls'][s])@np.asarray(coefficients[s])
                        delta=values-base;mean_delta=100*float(delta.mean());rad=196*float(delta.std(ddof=1))/math.sqrt(len(delta))
                        paired.append(dict(delta_pp=mean_delta,ci95=[mean_delta-rad,mean_delta+rad]))
                    report['paired'].append(dict(n=r['completed_per_seat'],seats=paired))
                log(kind='cohort_complete',completed_per_seat=r['completed_per_seat'],target_per_seat=a.games,
                    seconds=r['seconds'],seats=stats,balanced_win_percent=mean)
            log(kind='evaluation_start',target_per_seat=a.games,label=label)
            result=evaluate_claim_order(search,opponent,a.games,log,updates=512,seed=a.seed,
                coefficients=coefficients,opening_depth=depth,stream_root=depth==4,
                cohort_size=a.cohort,cohort_callback=cohort_done)
            atomic_json(out/f'depth{depth}_final.json',result)
            log(kind='variant_complete',seconds=time.perf_counter()-variant_start)
            search.clear();del search;gc.collect();torch.cuda.empty_cache()
        current.clear();log(kind='comparison_complete_training_paused',seconds=time.perf_counter()-started)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs55_depth_comparison_20261106')
    p.add_argument('--main',default='artifacts/pbs55_20261105/main');p.add_argument('--round',type=int,default=29)
    p.add_argument('--games',type=int,default=512);p.add_argument('--cohort',type=int,default=128)
    p.add_argument('--seed',type=int,default=2026110611)
    a=p.parse_args()
    try:main(a)
    except Exception:
        error=dict(kind='comparison_failed',error=traceback.format_exc())
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True);atomic_json(out/'failure.json',error)
        for path in (out/'summary.json',Path(a.main)/'depth_comparison.json'):
            old=json.loads(path.read_text()) if path.exists() else {};old['status']=error;atomic_json(path,old)
        raise
