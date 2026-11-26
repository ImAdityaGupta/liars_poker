"""Finite matched fixed-CALL-leaf depth comparison; no learning or NN leaves."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,json,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_call_depth import CallDepthSearch
from scripts.pbs_simple_leaf_search import SimpleLeafSearch
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs30_range_eval import fractional_summary
from scripts.run_pbs30 import atomic_json


def summary(scores):
    a=np.asarray(scores);n=a.shape[1];means=100*a.mean(1);se=100*a.std(1,ddof=1)/np.sqrt(n)
    avg=means.mean();radius=1.96*np.sqrt(np.square(se).sum())/2
    return dict(trajectories_per_seat=n,per_seat=means.tolist(),seat_ci95=np.stack((means-1.96*se,means+1.96*se),1).tolist(),
                balanced=float(avg),balanced_ci95=[float(avg-radius),float(avg+radius)])


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);start=time.perf_counter();active='setup'
    def log(**kw):
        row=dict(arm=active,**kw,elapsed=time.perf_counter()-start,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',row)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert Path('artifacts/pbs_strong_B_20261112/PAUSE').exists()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');op=Opponent55(path=a.opponent);op.tag='hybrid152k'
    manifest=dict(games_per_seat=a.games,updates=a.updates,seed=a.seed,opponent=a.opponent,
        leaf='opponent forced CALL after final free action',depths=[4,2],sampling='pre-update linear private iterate; phase-zero reach-aware average belief handoff',
        numerical_mode='float32 highest, deterministic reductions',metric='fixed-opponent win rate, not exploitability')
    if a.resume_partial:
        old=json.loads((out/'manifest.json').read_text())
        for key in ('games_per_seat','updates','seed','opponent','sampling'):assert old[key]==manifest[key],key
    atomic_json(out/'manifest.json',manifest);results={};scores={}
    for depth in (4,2):
        active=f'depth{depth}';path=out/f'games_{active}.json'
        if depth==2 and a.baseline:
            original=json.loads(Path(a.baseline).read_text())
            assert original['seed']==a.seed and original['updates']==a.updates and original['games_per_seat']>=a.games
            assert original['opening_depth']==2 and original['complete']
            r={**original,'scores':[s[:a.games] for s in original['scores']], 'games_per_seat':a.games,
               'controls':[s[:a.games] for s in original['controls']],
               'reused_from':a.baseline,'timing_games_per_seat':original['games_per_seat'],
               'timing_note':'Times and search-query count refer to complete saved baseline run, not this reused prefix.'}
            r['seats']=[fractional_summary(s) for s in r['scores']]
            r['gap_percent']=100-sum(s['win_percent'] for s in r['seats'])
            radius=196*sum(s['standard_error']**2 for s in r['seats'])**.5
            r['gap_ci95']=[r['gap_percent']-radius,r['gap_percent']+radius]
            atomic_json(path,r)
        elif path.exists():
            r=json.loads(path.read_text());assert r['seed']==a.seed and r['updates']==a.updates and r['games_per_seat']==a.games
        else:
            if depth==4:search=CallDepthSearch(d,t,depth=4)
            else:search=SimpleLeafSearch(d,t,HalfCallValue(d,t,c).eval(),mode='call',batches=(16,32,64),adaptive=True)
            log(kind='game_start',games_per_seat=a.games,updates=a.updates,depth=depth)
            prior=None;partial_path=out/f'partial_{active}.json'
            if a.resume_partial and partial_path.exists():
                prior=json.loads(partial_path.read_text())
                assert prior['completed_per_seat']==len(prior['scores'][0])
                log(kind='resuming_saved_cohort',completed_per_seat=prior['completed_per_seat'])
            def partial(r):
                if prior:r['seconds']+=prior['seconds']
                atomic_json(out/f'partial_{active}.json',r)
                log(kind='cohort_complete',summary=summary(r['scores']),seconds=r['seconds'],completed_per_seat=r['completed_per_seat'])
            with torch.no_grad():
                r=evaluate_claim_order(search,op,a.games,log,updates=a.updates,seed=a.seed,controls=False,
                    cohort_size=a.cohort,cohort_callback=partial,resume_scores=None if prior is None else prior['scores'])
            if prior:
                r['seconds']+=prior['seconds'];r['prior_segment_seconds']=prior['seconds']
            if hasattr(search,'opening_policy'):
                torch.save(search.opening_policy,out/f'opening_{active}.pt')
                p=(search.opening_policy*d.sum(1).cpu()[None]).sum(1)
                r['opening_action_probabilities']=p.tolist()
            atomic_json(path,r);search.clear();del search;gc.collect();torch.cuda.empty_cache()
        scores[active]=r['scores'];results[active]=dict(**summary(r['scores']),seconds=r['seconds'],opening_seconds=r['opening_seconds'],search_queries=r['search_queries'],
            timing_games_per_seat=r.get('timing_games_per_seat',r['games_per_seat']),resumed_trajectories_per_seat=r.get('resumed_trajectories_per_seat',0))
        atomic_json(out/'results.json',results);log(kind='arm_complete',summary=results[active])
    results['paired_depth4_minus_depth2']=summary(np.asarray(scores['depth4'])-np.asarray(scores['depth2']))
    atomic_json(out/'results.json',results);log(kind='complete',summary=results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--games',type=int,default=256)
    p.add_argument('--updates',type=int,default=512);p.add_argument('--cohort',type=int,default=64)
    p.add_argument('--seed',type=int,default=141949);p.add_argument('--opponent',default='artifacts/reference_hybrid152k/average_policy')
    p.add_argument('--baseline',default='')
    p.add_argument('--resume-partial',action='store_true')
    p.add_argument('--detach',action='store_true');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.detach:
        with (out/'runner.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u',__file__,*[z for z in sys.argv[1:] if z!='--detach']],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(out/'launch.json',dict(pid=proc.pid,args=vars(a)));print(json.dumps(dict(pid=proc.pid)));raise SystemExit
    try:main(a)
    except Exception:atomic_json(out/'failed.json',dict(error=traceback.format_exc()));raise
