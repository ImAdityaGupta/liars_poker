"""Bounded range-aware policy library: train-only medoids, no value-label fitting."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse,fcntl,gc,json,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.run_pbs_half_baseline_fit import load_data
from scripts.pbs55_runtime import game55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_simple_leaf_search import SimpleLeafEngine
from scripts.pbs_frozen_shallow import profile_payoffs
from scripts.pbs_shallow_menu import cross_profile_payoff,ShallowMenuEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs55_weighted_learning import hand_weights
from scripts.run_pbs30 import atomic_json,save


def medoids(f,count):
    """Deterministic Lloyd clustering of public features; return real train rows."""
    if len(f)<=count:return torch.arange(len(f),device=f.device)
    chosen=[int((f-f.mean(0)).square().sum(1).argmin())]
    distance=(f-f[chosen[0]]).square().sum(1)
    for _ in range(count-1):
        chosen.append(int(distance.argmax()));distance=torch.minimum(distance,(f-f[chosen[-1]]).square().sum(1))
    centers=f[chosen].clone()
    for _ in range(12):
        dd=(f.square().sum(1)[:,None]+centers.square().sum(1)[None]-2*f@centers.T).clamp_min(0)
        assignment=dd.argmin(1)
        totals=torch.zeros_like(centers).index_add_(0,assignment,f)
        nums=torch.bincount(assignment,minlength=count)
        centers=torch.where(nums[:,None]>0,totals/nums[:,None].clamp_min(1),centers)
    dd=(f.square().sum(1)[:,None]+centers.square().sum(1)[None]-2*f@centers.T).clamp_min(0)
    return dd.argmin(0).unique()


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);began=time.perf_counter()
    def log(**kw):
        row=dict(**kw,elapsed=time.perf_counter()-began,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',row)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    after=Path(a.after);log(kind='waiting_for_curriculum')
    while True:
        if (after/'failed.json').exists():raise RuntimeError('Prior study failed.')
        status=json.loads((after/'status.json').read_text()) if (after/'status.json').exists() else {}
        if status.get('kind')=='complete':break
        time.sleep(10)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    assert Path('artifacts/pbs_strong_B_20261112/PAUSE').exists()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    state,data,train,cal,test,_=load_data();del state;gc.collect()
    d,t,c=game55('cuda');net=HalfCallValue(d,t,c).eval();h=len(d)
    x,y=data['x'].cuda(),data['y'].cuda();features=torch.log1p(h*torch.cat((x,y),1));keys=2*data['last']+data['actor']
    predicted={name:[torch.empty_like(x),torch.empty_like(y)] for name in ('nearest','smooth')}
    frontier=torch.where((cal|test)&data['is_fresh'])[0].cuda();frontier_keys=keys[frontier.cpu()].cuda()
    menu_pred={u:[torch.empty_like(x[frontier]),torch.empty_like(y[frontier])] for u in (16,64,256)}
    menu_times={u:0. for u in menu_pred};menu_gaps={u:[] for u in menu_pred};menu_parity=0.;menu_checked=False
    build_seconds=inference_seconds=0.;bank=[];groups=[]
    with torch.no_grad():
        for key in keys.unique().tolist():
            ids=torch.where(keys==key)[0].cuda();ti=torch.where((keys==key)&train)[0].cuda()
            start=time.perf_counter();selected=ti[medoids(features[ti],8)] if len(ti) else ti
            assert bool(train[selected.cpu()].all())
            uniform=d.new_full((1,h),1/h)
            sx=x[selected] if len(selected) else uniform;sy=y[selected] if len(selected) else uniform
            if a.include_neutral and len(selected):sx=torch.cat((sx,uniform));sy=torch.cat((sy,uniform))
            count=len(sx)
            tr=SharedMassTree(d,t,key//2,key%2,depth=2);e=SimpleLeafEngine(tr,net,count,mode='call',graph=True)
            e.run(sx,sy,128);payoff=profile_payoffs(e)
            assert bool((payoff.abs()<=d[None]+1e-7).all())
            cross=cross_profile_payoff(e,include_call=a.include_call);menu_count=count+int(a.include_call)
            torch.cuda.synchronize();build_seconds+=time.perf_counter()-start
            mi=torch.where(frontier_keys==key)[0]
            if len(mi):
                cap=min(16,len(mi));solver=ShallowMenuEngine(d,cross,menu_count,cap,actor=key%2,graph=True)
                for budget in menu_pred:
                    torch.cuda.synchronize();tick=time.perf_counter()
                    for qids in mi.split(cap):
                        chosen_rows=frontier[qids];mr=solver.run(x[chosen_rows],y[chosen_rows],budget)
                        assert bool(torch.isfinite(mr['gap']).all()) and float(mr['gap'].min())>-2e-5
                        for seat in (0,1):menu_pred[budget][seat][qids]=mr['values'][seat]
                        menu_gaps[budget].extend(mr['gap'].cpu().tolist())
                    torch.cuda.synchronize();menu_times[budget]+=time.perf_counter()-tick
                if not menu_checked:
                    first=frontier[mi[:cap]];slow=ShallowMenuEngine(d,cross,menu_count,cap,actor=key%2,graph=False)
                    ra=solver.run(x[first],y[first],32);rb=slow.run(x[first],y[first],32)
                    menu_parity=max(float((ra['values'][s]-rb['values'][s]).abs().max()) for s in (0,1))
                    assert menu_parity<2e-6;menu_checked=True;del slow,ra,rb
                del solver,mr
            start=time.perf_counter();centers=features[selected] if len(selected) else torch.log1p(h*torch.cat((uniform,uniform),1))
            if a.include_neutral and len(selected):centers=torch.cat((centers,torch.log1p(h*torch.cat((uniform,uniform),1))))
            dd=(features[ids].square().sum(1)[:,None]+centers.square().sum(1)[None]-2*features[ids]@centers.T).clamp_min(0)
            nearest=dd.argmin(1)
            # Smooth mixture over public policy profiles; temperature depends only on training features.
            train_dd=(features[ti].square().sum(1)[:,None]+centers.square().sum(1)[None]-2*features[ti]@centers.T).clamp_min(0)
            temperature=train_dd.min(1).values.median().clamp_min(1e-3) if len(ti) else d.new_tensor(1.)
            weights=torch.softmax(-dd/temperature,1)
            m0,m1=y[ids]@d.T,x[ids]@d
            v0=torch.matmul(y[ids][None],payoff.transpose(1,2)).permute(1,0,2)/m0[:,None].clamp_min(1e-30)
            v1=-torch.matmul(x[ids][None],payoff).permute(1,0,2)/m1[:,None].clamp_min(1e-30)
            for seat,v in enumerate((v0,v1)):
                predicted['nearest'][seat][ids]=v[torch.arange(len(ids),device=d.device),nearest]
                predicted['smooth'][seat][ids]=(weights[:,:,None]*v).sum(1)
            torch.cuda.synchronize();inference_seconds+=time.perf_counter()-start
            bank.append(dict(key=key,centers=centers.cpu(),payoff=payoff.cpu(),cross_payoff=cross.cpu(),temperature=float(temperature),train_ids=selected.cpu(),menu_count=menu_count,include_call=a.include_call))
            groups.append(dict(key=key,rows=len(ids),prototypes=len(selected)));log(kind='prototype_group',**groups[-1])
            del e,tr,payoff,cross,v0,v1;gc.collect();torch.cuda.empty_cache()
        hw=hand_weights(d,x,y,.1);results=dict(build_seconds=build_seconds,inference_seconds=inference_seconds,groups=groups,arms={})
        for name,values in predicted.items():
            err=torch.stack([((values[s]-data[f'v{s}'].cuda()).square()*hw[s]).sum(1) for s in (0,1)],1)
            scores={}
            for label,mask in [('fresh_calibration',cal&data['is_fresh']),('fresh_test',test&data['is_fresh']),('historical_test',test&~data['is_fresh'])]:
                z=err[mask];scores[label]=dict(rows=len(z),rmse=float(z.mean().sqrt()),seat_rmse=z.mean(0).sqrt().tolist())
            results['arms'][name]=scores
        chosen=min(results['arms'],key=lambda name:results['arms'][name]['fresh_calibration']['rmse'])
        results['menu']={};results['menu_graph_parity']=menu_parity
        results['include_call']=a.include_call;results['include_neutral']=a.include_neutral
        for budget,values in menu_pred.items():
            err=torch.stack([((values[s]-data[f'v{s}'][frontier.cpu()].cuda()).square()*hw[s][frontier]).sum(1) for s in (0,1)],1)
            scores=dict(seconds=menu_times[budget],mean_restricted_gap_percent=50*sum(menu_gaps[budget])/len(menu_gaps[budget]))
            for label,mask in [('calibration',cal[frontier.cpu()]),('test',test[frontier.cpu()])]:
                z=err[mask];scores[label]=dict(rows=len(z),rmse=float(z.mean().sqrt()),seat_rmse=z.mean(0).sqrt().tolist())
            results['menu'][str(budget)]=scores
        results['chosen']=chosen;atomic_json(out/'results.json',results)
        save(out/'bank.pt',dict(groups=bank,selector='log1p(H*reach), 8 training-only medoids; nearest or smooth public mixture'))
        save(out/'cache.pt',dict(updates=128,baseline_kind=f'prototype8_{chosen}',values=[v.cpu() for v in predicted[chosen]],done=torch.ones(len(x),dtype=torch.bool),
            **{q:data[q] for q in ('last','actor','history_lo','history_hi','x','y')}))
    log(kind='raw_complete',results=results['arms'],chosen=chosen)
    del net,predicted,x,y,features;gc.collect();torch.cuda.empty_cache();fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    if not a.skip_fit and results['arms'][chosen]['fresh_calibration']['rmse']<.16:
        log(kind='matched_fit_start')
        subprocess.run([sys.executable,'-u','scripts/run_pbs_half_baseline_fit.py','--out',str(out/'fit'),'--shallow-screen',str(out/'cache.pt')],check=True)
        subprocess.run([sys.executable,'scripts/analyze_pbs_half_baseline_fit.py','--out',str(out/'fit')],check=True)
    else:log(kind='fit_skipped',reason='No prototype baseline cleared calibration RMSE .16')
    log(kind='complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--after',required=True);p.add_argument('--detach',action='store_true')
    p.add_argument('--include-call',action='store_true');p.add_argument('--include-neutral',action='store_true');p.add_argument('--skip-fit',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.detach:
        with (out/'runner.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u',__file__,*[arg for arg in sys.argv[1:] if arg!='--detach']],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=proc.pid)));raise SystemExit(0)
    try:main(a)
    except Exception:
        atomic_json(out/'failed.json',dict(error=traceback.format_exc()));raise
