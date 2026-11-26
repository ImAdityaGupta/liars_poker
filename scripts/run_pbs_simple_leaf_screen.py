"""Bounded GPU screen of shallow restricted solves and network-free leaves."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse,fcntl,gc,json,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_half_call_baseline import HalfCallValue,grouped_best_action_then_call
from scripts.pbs_simple_leaf_search import SimpleLeafEngine,SimpleLeafSearch,restricted_gap,HalfStencil
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs55_weighted_learning import hand_weights
from scripts.pbs_ply4_study_analysis import public_fold
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.run_pbs30 import atomic_json,save


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    began=time.perf_counter()
    def log(**kw):
        row=dict(**kw,elapsed=time.perf_counter()-began,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',row)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    log(kind='waiting_for_gpu_lock')
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    assert Path('artifacts/pbs_strong_B_20261112/PAUSE').exists()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');net=HalfCallValue(d,t,c).eval()
    z=torch.load('artifacts/pbs_ply4_study_20261114/strong_early/targets.pt',map_location='cpu',weights_only=False)['queries']
    ix=torch.where(public_fold(z['history_lo'],z['history_hi'])==1)[0]
    z={k:v[ix].cuda() for k,v in z.items() if torch.is_tensor(v)}
    weights=hand_weights(d,z['x'],z['y'],.1)
    @torch.no_grad()
    def describe(v):
        e=torch.stack([((v[s]-z[f'v{s}']).square()*weights[s]).sum(1) for s in (0,1)],1)
        return dict(rmse=float(e.mean().sqrt()),seat_rmse=e.mean(0).sqrt().tolist())
    results=dict(test_rows=len(ix),note='Saved approximate target agreement and small fixed-opponent smoke; not exploitability.',baselines={},restricted={},games={})
    with torch.no_grad():
        cv=net.call_values(z['last'],z['x'],z['y'],z['actor'])
        one=grouped_best_action_then_call(d,net.call_payoff,z['last'],z['x'],z['y'],z['actor'])
        half=tuple(.5*(cv[s]+one[s]) for s in (0,1))
        results['baselines']={'call':describe(cv),'half':describe(half)}
        # GPU graph/eager equivalence and freshly recomputed half baseline.
        last=56;tr=SharedMassTree(d,t,last,0,depth=2)
        x,y=z['x'][:2],z['y'][:2]
        gate={}
        for mode in ('call','half','learned'):
            engines=[SimpleLeafEngine(tr,net,2,mode=mode,graph=g) for g in (False,True)]
            rr=[e.run(x,y,32) for e in engines]
            err=max(float((rr[0]['values'][s]-rr[1]['values'][s]).abs().max()) for s in (0,1))
            assert err<2e-5,(mode,err)
            gate[mode]=err
            del engines,rr;gc.collect();torch.cuda.empty_cache()
        results['gpu_gate_max_value_error']=gate;log(kind='gpu_gate_passed',errors=gate)
        # Each solver is run to completion; the average strategy is scored.
        predicted={u:[torch.empty_like(z['x']),torch.empty_like(z['y'])] for u in (128,512,2048)}
        gaps={u:[] for u in predicted};timings={u:0. for u in predicted}
        builds=0.;keys=2*z['last']+z['actor']
        for key in keys.unique().tolist():
            rows=torch.where(keys==key)[0];last,actor=key//2,key%2
            tr=SharedMassTree(d,t,last,actor,depth=2)
            torch.cuda.synchronize();start=time.perf_counter()
            engine=SimpleLeafEngine(tr,net,len(rows),mode='call',graph=True)
            torch.cuda.synchronize();builds+=time.perf_counter()-start
            for u in predicted:
                start=time.perf_counter();r=engine.run(z['x'][rows],z['y'][rows],u)
                gap=restricted_gap(engine);torch.cuda.synchronize();timings[u]+=time.perf_counter()-start
                assert bool(torch.isfinite(gap).all()) and float(gap.min())>-2e-5
                gaps[u].extend(gap.cpu().tolist())
                for s in (0,1):predicted[u][s][rows]=r['values'][s]
            del engine,tr,r;gc.collect();torch.cuda.empty_cache()
            log(kind='restricted_group',last=last,actor=actor,rows=len(rows),completed=sum(len(v) for v in gaps.values())//3,total=len(ix))
        for u,v in predicted.items():
            results['restricted'][str(u)]={**describe(v), 'solve_seconds':timings[u],
                'restricted_mean_gap_percent':50*sum(gaps[u])/len(gaps[u]),'restricted_max_gap_percent':50*max(gaps[u])}
        results['restricted_build_seconds']=builds
        save(out/'restricted_predictions.pt',dict(test_indices=ix,predicted={u:[v.cpu() for v in vv] for u,vv in predicted.items()}))
    atomic_json(out/'results.json',results);log(kind='restricted_complete',results=results['restricted'])
    del predicted,z,weights;gc.collect();torch.cuda.empty_cache()
    # Same 256-update two-action block protocol, same trajectory uniforms.
    # Re-solve at block boundaries; continuation forecasts are not executed.
    opponent=Opponent55(path='artifacts/reference_hybrid152k/average_policy')
    model_state=torch.load('artifacts/pbs_half_baseline_fit_20261114/half_141920_selected.pt',map_location='cpu',weights_only=False)
    for mode in ('half','learned'):
        net=HalfCallValue(d,t,c).eval()
        if mode=='learned':
            with torch.no_grad():
                for k,p in net.named_parameters():p.copy_(model_state['model'][k])
        engine=SimpleLeafSearch(d,t,net,mode=mode,refresh=4,batches=(4,8,16),adaptive=True)
        log(kind='game_start',mode=mode,games_per_seat=a.games,updates=a.updates)
        with torch.no_grad():
            scored=evaluate_claim_order(engine,opponent,a.games,lambda **kw:log(mode=mode,**kw),
                updates=a.updates,seed=141925,controls=False,cohort_size=a.games)
        atomic_json(out/f'games_{mode}.json',scored)
        results['games'][mode]=dict(seats=scored['seats'],seconds=scored['seconds'],opening_seconds=scored['opening_seconds'],
            search_queries=scored['search_queries'],games_per_seat=a.games,updates=a.updates)
        atomic_json(out/'results.json',results);log(kind='game_complete',mode=mode,summary=results['games'][mode])
        engine.clear();del engine,net;gc.collect();torch.cuda.empty_cache()
    results['seconds']=time.perf_counter()-began;results['complete']=True;atomic_json(out/'results.json',results);log(kind='complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--games',type=int,default=64)
    p.add_argument('--updates',type=int,default=256);p.add_argument('--detach',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.detach:
        with (out/'runner.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u',__file__,'--out',a.out,'--games',str(a.games),'--updates',str(a.updates)],
                stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=proc.pid)));raise SystemExit(0)
    try:main(a)
    except Exception:
        atomic_json(out/'failed.json',dict(error=traceback.format_exc()));raise
