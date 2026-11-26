"""Finite last-claim policy-matrix baseline study, then optional matched fits."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse,fcntl,gc,json,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.run_pbs_half_baseline_fit import load_data
from scripts.pbs55_runtime import game55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_simple_leaf_search import SimpleLeafEngine,restricted_gap
from scripts.pbs_frozen_shallow import profile_payoff,matrix_values
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs55_weighted_learning import hand_weights
from scripts.run_pbs30 import atomic_json,save


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);began=time.perf_counter()
    def log(**kw):
        row=dict(**kw,elapsed=time.perf_counter()-began,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',row)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    after=Path(a.after);log(kind='waiting_for_prior_study')
    while True:
        if (after/'failed.json').exists():raise RuntimeError('Prior study failed; inspect before proceeding.')
        status=json.loads((after/'status.json').read_text()) if (after/'status.json').exists() else {}
        if status.get('kind')=='complete':break
        time.sleep(10)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    assert Path('artifacts/pbs_strong_B_20261112/PAUSE').exists()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');net=HalfCallValue(d,t,c).eval();h=len(d);k=t.shape[-1]
    assert torch.equal(d,d.T) and torch.equal(t,t.transpose(0,1))
    uniform=d.new_full((1,h),1/h);bank=d.new_empty((2,k,h,h));gaps=[];parity=0.
    with torch.no_grad():
        tick=time.perf_counter()
        for last in range(k):
            if last==k-1:bank[0,last]=net.call_payoff[last]
            else:
                tr=SharedMassTree(d,t,last,0,depth=2);e=SimpleLeafEngine(tr,net,1,mode='call',graph=True)
                r=e.run(uniform,uniform,128);bank[0,last]=profile_payoff(e)
                v0=(uniform@bank[0,last].T)/(uniform@d.T)
                v1=-(uniform@bank[0,last])/(uniform@d)
                parity=max(parity,*[float((v-r['values'][s]).abs().max()) for s,v in enumerate((v0,v1))])
                gaps.append(float(restricted_gap(e)[0]));del e,tr,r;gc.collect();torch.cuda.empty_cache()
            bank[1,last]=-bank[0,last].T
            if last%10==0:log(kind='matrix_bank',last=last,total=k)
        torch.cuda.synchronize();bank_seconds=time.perf_counter()-tick
        assert parity<3e-6,parity
        assert bool((bank.abs()<=d[None,None]+1e-7).all())
        save(out/'payoff_bank.pt',dict(payoff=bank.cpu(),updates=128,reference='uniform reach factors; exact chance blockers',p2='seat-mirrored legal P1 profile'))
        state,data,train,cal,test,_=load_data();del state;gc.collect()
        x,y,last,actor=[data[q].cuda() for q in ('x','y','last','actor')]
        tick=time.perf_counter();v=matrix_values(d,bank,last,x,y,actor);torch.cuda.synchronize()
        inference_seconds=time.perf_counter()-tick
        # Compare on the fixed diagnostic panel; choose follow-up only using calibration.
        hw=hand_weights(d,x,y,.1);err=torch.stack([((v[s]-data[f'v{s}'].cuda()).square()*hw[s]).sum(1) for s in (0,1)],1)
        results=dict(bank_seconds=bank_seconds,bank_mib=bank.numel()*4/2**20,parity_max_error=parity,
            all_rows=len(last),inference_seconds=inference_seconds,mean_uniform_restricted_gap_percent=50*sum(gaps)/len(gaps),groups={})
        for name,mask in [('fresh_calibration',cal&data['is_fresh']),('fresh_test',test&data['is_fresh']),('historical_test',test&~data['is_fresh'])]:
            z=err[mask];results['groups'][name]=dict(rows=len(z),rmse=float(z.mean().sqrt()),seat_rmse=z.mean(0).sqrt().tolist())
        atomic_json(out/'results.json',results);log(kind='raw_comparison',results=results)
        save(out/'cache.pt',dict(updates=128,baseline_kind='frozen_uniform_shallow_profile',values=[z.cpu() for z in v],done=torch.ones(len(last),dtype=torch.bool),
            **{q:data[q] for q in ('last','actor','history_lo','history_hi','x','y')}))
    del bank,net,v,x,y,hw,err;gc.collect();torch.cuda.empty_cache();fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    # A deliberately loose screening gate: do not spend eight minutes fitting a grossly inaccurate offset.
    if results['groups']['fresh_calibration']['rmse']<.22:
        command=[sys.executable,'-u','scripts/run_pbs_half_baseline_fit.py','--out',str(out/'fit'),'--shallow-screen',str(out/'cache.pt')]
        log(kind='matched_fit_start',command=command);subprocess.run(command,check=True)
    else:log(kind='fit_skipped',reason='Calibration RMSE above predeclared .22 gate')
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
