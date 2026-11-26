"""Label saved frontier PBSs with deeper CALL search, compare cold residual fits."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,json,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_representation import RepresentationValue,compact_state
from scripts.pbs_call_teacher_research import CallTeacher,label_frontiers,frontier_weights,append_report
from scripts.pbs_protected_supervision import ProtectedReplay
from scripts.pbs55_weighted_learning import fit_weighted
from scripts.probe_pbs_protected_supervision import scores
from scripts.run_pbs30 import atomic_json,save


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    assert torch.cuda.is_available();torch.set_num_threads(1);torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    start=time.perf_counter()
    def log(**kw):
        event=dict(**kw,elapsed=time.perf_counter()-start,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    d,t,c=game55('cuda');path=out/'targets.pt'
    if not path.exists():
        q=torch.load(a.capture,map_location='cpu',weights_only=False)['queries']
        teacher=CallTeacher(d,t,a.updates)
        log(kind='teacher_start',seconds=a.seconds,capture=a.capture)
        labels,stats=label_frontiers(teacher,q,log,seconds=a.seconds,seed=a.seed)
        teacher.clear();del teacher,q;gc.collect();torch.cuda.empty_cache()
        assert labels is not None
        replay=ProtectedReplay(capacity=200000,seed=a.seed);replay.add(labels,0,1)
        save(path,dict(labels=labels,stats=stats,replay=replay.state_dict()))
    cached=torch.load(path,map_location='cpu',weights_only=False)
    replay=ProtectedReplay(capacity=200000,seed=a.seed);replay.load_state_dict(cached['replay'])
    data=replay.data;early=(data['query_ply']==4)&(data['last']<56)
    gate=dict(rows=len(data['last']),early_nonterminal=int(early.sum()),
              early_heldout=int((early&data['validation']).sum()),heldout=int(data['validation'].sum()))
    log(kind='label_gate',**gate)
    assert gate['early_heldout']>=4 and gate['early_nonterminal']>=32,('Too few early histories for fit',gate)
    results={}
    # First two arms share exact inputs/init/data. Third removes half-baseline
    # input work as the intended deployment path; it is not a pure offset ablation.
    for arm in ('call_matched','half_matched','call_compact'):
        result_path=out/f'{arm}.json'
        if result_path.exists():results[arm]=json.loads(result_path.read_text());continue
        torch.manual_seed(a.seed+501)
        net=(RepresentationValue(d,t,c,kind='augmented_density',baseline='call') if arm=='call_compact' else
             HalfCallValue(d,t,c,offset='half' if arm=='half_matched' else 'call')).eval()
        opt=torch.optim.Adam(net.parameters(),lr=1e-4)
        before=scores(net,data);log(kind='fit_arm',arm=arm,inputs=net.input_size)
        fit=fit_weighted(net,opt,[data],steps=8000,batch=1024,lr=1e-4,log=lambda **kw:log(arm=arm,**kw),
            sampling_weights=frontier_weights(data),validation_mask=data['validation'],diagnostics=True)
        after=scores(net,data)
        save(out/f'{arm}.pt',dict(model=compact_state(net),model_config=net.config(),optimizer=opt.state_dict(),fit=fit))
        results[arm]=dict(fit=fit,before=before,after=after,inputs=net.input_size)
        atomic_json(result_path,results[arm]);del net,opt;gc.collect();torch.cuda.empty_cache()
    final=dict(complete=True,gate=gate,label_stats=cached['stats'],fits=results,seconds=time.perf_counter()-start)
    atomic_json(out/'results.json',final)
    lines=['Protected deeper-CALL teacher preparation completed. Saved old-model queries were relabelled; no hybrid targets were used.',
           '',f"Nonterminal ply-four rows: **{gate['early_nonterminal']}**, including **{gate['early_heldout']}** held-out rows. These labels are from four-ply CALL games, not full-game oracle values.",
           '', '| Fit | Inputs | Initial held-out RMSE | Selected RMSE | Selected update |', '|---|---:|---:|---:|---:|']
    for arm,z in results.items():
        f=z['fit'];lines.append(f"| {arm} | {z['inputs']} | {f['initial_rmse']['all']:.5f} | {f['rmse']['all']:.5f} | {f['selected_step']} |")
    lines+=['','The first two rows isolate the residual offset. The compact CALL row also changes the inputs, omitting the half-mixture features to reduce inference work.',
            '','Detailed provenance, convergence gaps and timings: `'+str(out)+'`. Lower error alone is not the policy promotion criterion.']
    append_report('\n'.join(lines));log(kind='complete',gate=gate)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_call_teacher_20261115/preparation')
    p.add_argument('--capture',default='artifacts/pbs_half_followup_20261115/frozen_capture.pt')
    p.add_argument('--seconds',type=float,default=1200);p.add_argument('--updates',type=int,default=512)
    p.add_argument('--seed',type=int,default=151625);p.add_argument('--detach',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.detach:
        with (out/'runner.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',*[v for v in sys.argv if v!='--detach']],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=child.pid)));raise SystemExit
    try:main(a)
    except Exception:
        atomic_json(out/'failed.json',dict(error=traceback.format_exc()));raise
