"""Choose a cheaper baseline using calibration PBSs, then repeat matched fits."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse,fcntl,gc,json,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_simple_leaf_search import SimpleLeafEngine,restricted_gap
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs55_weighted_learning import hand_weights
from scripts.pbs_ply4_study_analysis import public_fold
from scripts.run_pbs30 import atomic_json,save


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);began=time.perf_counter()
    def log(**kw):
        row=dict(**kw,elapsed=time.perf_counter()-began,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',row)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    after=Path(a.after);log(kind='waiting_for_followup')
    while True:
        if (after/'failed.json').exists():raise RuntimeError('Preceding follow-up failed; inspect before more work.')
        status=json.loads((after/'status.json').read_text()) if (after/'status.json').exists() else {}
        if status.get('kind')=='complete':break
        time.sleep(10)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    assert Path('artifacts/pbs_strong_B_20261112/PAUSE').exists()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');net=HalfCallValue(d,t,c).eval()
    data=torch.load('artifacts/pbs_ply4_study_20261114/strong_early/targets.pt',map_location='cpu',weights_only=False)['queries']
    fold=public_fold(data['history_lo'],data['history_hi']);ids=torch.where(fold<=1)[0];fold=fold[ids].cuda()
    z={k:v[ids].cuda() for k,v in data.items() if torch.is_tensor(v)};del data
    weights=hand_weights(d,z['x'],z['y'],.1);budgets=(1,4,8,16,32,64,128)
    pred={u:[torch.empty_like(z['x']),torch.empty_like(z['y'])] for u in budgets}
    times={u:0. for u in budgets};gaps={u:[] for u in budgets}
    with torch.no_grad():
        keys=2*z['last']+z['actor']
        for key in keys.unique().tolist():
            ix=torch.where(keys==key)[0];tr=SharedMassTree(d,t,key//2,key%2,depth=2)
            e=SimpleLeafEngine(tr,net,len(ix),mode='call',graph=True)
            for u in budgets:
                torch.cuda.synchronize();tick=time.perf_counter();r=e.run(z['x'][ix],z['y'][ix],u)
                torch.cuda.synchronize();times[u]+=time.perf_counter()-tick
                for s in (0,1):pred[u][s][ix]=r['values'][s]
                gaps[u].extend(restricted_gap(e).cpu().tolist())
            log(kind='curve_group',last=key//2,rows=len(ix));del e,tr,r;gc.collect();torch.cuda.empty_cache()
        results={'budgets':{},'selection_rule':'Smallest of 8,16,32,64,128 within 15% of 128-update CALIBRATION combined RMSE; test excluded from choice.'}
        for u in budgets:
            err=torch.stack([((pred[u][s]-z[f'v{s}']).square()*weights[s]).sum(1) for s in (0,1)],1)
            row=dict(seconds=times[u],mean_restricted_gap_percent=50*sum(gaps[u])/len(gaps[u]))
            for f,name in ((0,'calibration'),(1,'test')):
                e=err[fold==f];row[name]=dict(rows=len(e),rmse=float(e.mean().sqrt()),seat_rmse=e.mean(0).sqrt().tolist())
            results['budgets'][str(u)]=row
        limit=1.15*results['budgets']['128']['calibration']['rmse']
        chosen=next(u for u in (8,16,32,64,128) if results['budgets'][str(u)]['calibration']['rmse']<=limit)
        results['chosen_updates']=chosen;atomic_json(out/'results.json',results)
        save(out/'predictions.pt',dict(ids=ids,fold=fold.cpu(),predicted={u:[v.cpu() for v in p] for u,p in pred.items()}))
    log(kind='curve_complete',chosen_updates=chosen,results=results['budgets'])
    del net,pred,z,weights;gc.collect();torch.cuda.empty_cache();fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    if chosen<128:
        command=[sys.executable,'-u','scripts/build_pbs_shallow_fit_cache.py','--out',str(out/f'updates{chosen}'),'--updates',str(chosen),'--fit']
        log(kind='cheap_baseline_fit_start',command=command);subprocess.run(command,check=True)
    log(kind='complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--after',required=True);p.add_argument('--detach',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.detach:
        with (out/'runner.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u',__file__,'--out',a.out,'--after',a.after],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=proc.pid)));raise SystemExit(0)
    try:main(a)
    except Exception:
        atomic_json(out/'failed.json',dict(error=traceback.format_exc()));raise
