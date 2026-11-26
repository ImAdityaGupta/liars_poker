"""Finite saved-PBS diagnosis: decisions under half leaves vs deeper CALL game."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,json,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_half_call_baseline import HalfCallValue,grouped_best_action_then_call
from scripts.pbs_simple_leaf_search import SimpleLeafEngine,HalfStencil
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_call_depth import CallTree,LayerCallDepthEngine
from scripts.pbs55_weighted_learning import hand_weights
from scripts.pbs55_query_learning import subset
from scripts.pbs_call_teacher_research import diverse_ids,append_report
from scripts.run_pbs30 import atomic_json,save


@torch.no_grad()
def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert torch.cuda.is_available();torch.set_num_threads(1);torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    started=time.perf_counter()
    def log(**kw):
        event=dict(**kw,seconds_elapsed=time.perf_counter()-started,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    d,t,c=game55('cuda');net=HalfCallValue(d,t,c).eval()
    capture=torch.load(a.capture,map_location='cpu',weights_only=False);q=capture['queries']
    # Select without looking at any target or policy score.
    ids=diverse_ids(q,((q['query_ply']==4)&(q['last']<56)).nonzero().flatten(),a.per_key,a.seed)
    q=subset(q,ids);save(out/'panel.pt',q)
    log(kind='panel',rows=len(ids),claims=q['last'].unique().tolist(),capture_round=capture['round'])
    all_rows=[];saved_groups=[]
    for key in sorted(set(zip(q['last'].tolist(),q['actor'].tolist()))):
        ix=((q['last']==key[0])&(q['actor']==key[1])).nonzero().flatten();last,actor=key
        x,y=q['x'][ix].cuda(),q['y'][ix].cuda();n=len(x);tick=time.perf_counter()
        # Independent formula/parity check at each real group, both seat orders.
        checks=[]
        for s in (0,1):
            cv=net.call_values(torch.full((n,),last,device='cuda'),x,y,s)
            one=grouped_best_action_then_call(d,net.call_payoff,torch.full((n,),last,device='cuda'),x,y,s)
            expected=tuple(.5*(cv[j]+one[j]) for j in (0,1))
            fast=HalfStencil(d,net.call_payoff,torch.full((n,),last,device='cuda'),s)(x,y)
            err=max(float((fast[j]-expected[j]).abs().max()) for j in (0,1))
            m=hand_weights(d,x,y,0.)
            zero=float(((fast[0]*m[0]).sum(1)+(fast[1]*m[1]).sum(1)).abs().max())
            assert err<3e-6 and zero<3e-6,(key,s,err,zero)
            checks.append(dict(actor=s,max_error=err,zero_sum=zero))
        # Actual and seat-mirrored games are separate diagnostics. Mirror is a
        # conditional-game symmetry check, not an additional observed history.
        for mirror in (False,True):
            xx,yy=(y,x) if mirror else (x,y);aa=1-actor if mirror else actor
            tr=SharedMassTree(d,t,last,aa,depth=2);roots=tr.parent==0
            arms={}
            for mode in ('call','half'):
                e=SimpleLeafEngine(tr,net,n,mode=mode,graph=True)
                r=e.run(xx,yy,a.updates)
                avg=e.pack(*e.averages[0]);arms[mode]=dict(policy=avg[:,roots].clone(),values=r['values'])
                del e,r,avg;gc.collect();torch.cuda.empty_cache()
            teacher=CallTree(d,t,last,aa,depth=4);e=LayerCallDepthEngine(teacher,n,graph=True)
            r=e.run(xx,yy,a.updates,values=True);avg=teacher.normalize_strategy(e.sums)
            reach=teacher.reaches(avg,xx,yy);v,qa=teacher.backup_one(avg,reach[1-aa],aa)
            root=teacher.parent==0;prob=avg[:,root];mass=yy@d.T if aa==0 else xx@d
            rootq=qa[:,root]/mass[:,None].clamp_min(1e-30)
            w=hand_weights(d,xx,yy,0.);wf=hand_weights(d,xx,yy,.1)
            metrics={}
            for name,z in arms.items():
                pp=z['policy'];reference=(prob*rootq).sum(1);candidate=(pp*rootq).sum(1)
                metrics[name]=dict(call_probability=((pp[:,0])*w[aa]).sum(1).tolist(),
                    root_tv=(.5*(pp-prob).abs().sum(1)*w[aa]).sum(1).tolist(),
                    substitution_loss_pp=(50*((reference-candidate)*w[aa]).sum(1)).tolist(),
                    seat_mse=[((z['values'][s]-r['values'][s]).square()*wf[s]).sum(1).tolist() for s in (0,1)])
            call_change=((arms['half']['policy'][:,0]-arms['call']['policy'][:,0])*w[aa]).sum(1)
            tv=(.5*(arms['half']['policy']-arms['call']['policy']).abs().sum(1)*w[aa]).sum(1)
            record=dict(last=last,actor=aa,mirror=mirror,rows=n,checks=checks,metrics=metrics,
                half_minus_call_probability=call_change.tolist(),half_call_tv=tv.tolist(),
                teacher_gap_percent=r['gap_percent'].tolist(),teacher_call_probability=(prob[:,0]*w[aa]).sum(1).tolist())
            all_rows.append(record)
            saved_groups.append(dict(last=last,actor=aa,mirror=mirror,indices=ix,rootq=rootq.cpu(),
                policies={name:z['policy'].cpu() for name,z in arms.items()},teacher_policy=prob.cpu()))
            atomic_json(out/'results.json',dict(groups=all_rows,complete=False))
            log(kind='group',last=last,actor=aa,mirror=mirror,rows=n,completed_groups=len(all_rows),
                half_loss_pp=sum(metrics['half']['substitution_loss_pp'])/n,
                call_loss_pp=sum(metrics['call']['substitution_loss_pp'])/n,seconds=time.perf_counter()-tick)
            del e,r,tr,teacher,avg,reach,v,qa,arms,prob,rootq;gc.collect();torch.cuda.empty_cache()
    summary={}
    for mirror in (False,True):
        selected=[z for z in all_rows if z['mirror']==mirror]
        mean=lambda key:sum(v for z in selected for v in z[key])/sum(z['rows'] for z in selected)
        summary[str(mirror)]={'rows':sum(z['rows'] for z in selected),'half_minus_call_probability':mean('half_minus_call_probability'),
                             'half_call_tv':mean('half_call_tv'),'teacher_gap_percent':mean('teacher_gap_percent')}
        for mode in ('call','half'):
            metrics=[z['metrics'][mode] for z in selected]
            flat=lambda key:[v for z in metrics for v in z[key]]
            summary[str(mirror)][mode]={key:sum(flat(key))/len(flat(key)) for key in ('call_probability','root_tv','substitution_loss_pp')}
            summary[str(mirror)][mode]['seat_rmse']=[(sum(v for z in metrics for v in z['seat_mse'][s])/summary[str(mirror)]['rows'])**.5 for s in (0,1)]
    result=dict(summary=summary,groups=all_rows,complete=True,seconds=time.perf_counter()-started,args=vars(a))
    atomic_json(out/'results.json',result);save(out/'root_details.pt',saved_groups)
    append_report('Saved-PBS action diagnosis completed. `'+str(out)+'` contains per-group actions, values and parity checks.\n\n'
                  'The substitution score changes only the first decision inside the four-ply CALL teacher game; it is not whole-game exploitability. '
                  'Mirrored rows test seat symmetry, not extra independent observations.\n\n```json\n'+json.dumps(summary,indent=2)+'\n```')
    log(kind='complete',summary=summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_call_teacher_20261115/diagnosis')
    p.add_argument('--capture',default='artifacts/pbs_half_followup_20261115/frozen_capture.pt')
    p.add_argument('--updates',type=int,default=512);p.add_argument('--per-key',type=int,default=2)
    p.add_argument('--seed',type=int,default=151623);p.add_argument('--detach',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.detach:
        args=[v for v in sys.argv if v!='--detach']
        with (out/'runner.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',*args],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=child.pid)));raise SystemExit
    try:main(a)
    except Exception:
        atomic_json(out/'failed.json',dict(error=traceback.format_exc()));raise
