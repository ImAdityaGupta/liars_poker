"""Reuse the captured PBSs, repair terminal labels, and fit a fresh B12 copy.

No re-collection, no repeated opening solve. Keeps original pilot artifacts.
The full-precision terminal policy is additionally scored in float64 on a
small set containing the worst previously negative certificates.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,json,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model,compact_state
from scripts.pbs_protected_supervision import ProtectedReplay,QueryTeacher,subset,summary
from scripts.pbs_selective_search import SelectiveSearch
from scripts.pbs_terminal_solver import TerminalEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs55_weighted_learning import fit_weighted
from scripts.probe_pbs_protected_supervision import scores
from scripts.run_pbs30 import atomic_json,save


def main(a):
    source=Path(a.source);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1);torch.manual_seed(8111463);torch.set_float32_matmul_precision('high')
    torch.use_deterministic_algorithms(True);start=time.perf_counter()
    def log(**kw):
        event=dict(**kw,elapsed=time.perf_counter()-start,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    pack=torch.load(source/'targets.pt',map_location='cpu',weights_only=False);q=pack['queries'];old={k:v.clone() for k,v in q.items()}
    d,t,c=game55('cuda');state=torch.load('artifacts/pbs_strong_B_20261112/checkpoint.pt',map_location='cpu',weights_only=False,mmap=True)
    net=make_model(d,t,c,state['model_config'],state['model']).eval();model_config=state['model_config']
    opt=torch.optim.Adam(net.parameters(),lr=1e-4);opt.load_state_dict(state['optimizer']);del state
    engine=SelectiveSearch(d,t,net,deep_updates=512,proposal_path='artifacts/reference_hybrid152k/average_policy')
    teacher=QueryTeacher(engine,terminal_updates=512)
    done=0;repaired=[]
    resume=(out/'targets.pt').exists()
    if resume:q=torch.load(out/'targets.pt',map_location='cpu',weights_only=False)['queries']
    keys=[] if resume else sorted(set(zip(q['last'][q['teacher_kind']==0].tolist(),q['actor'][q['teacher_kind']==0].tolist())))
    for last,actor in keys:
        ids=((q['teacher_kind']==0)&(q['last']==last)&(q['actor']==actor)).nonzero().flatten()
        for ix in ids.split(teacher.batch(last)):
            rec,_=teacher.solve(q,ix)
            for k in ('v0','v1','terminal_gap_percent'):q[k][ix]=rec[k]
            done+=len(ix);repaired.extend(ix.tolist())
            log(kind='terminal_relabel',completed=done,last=last,min_gap=float(rec['terminal_gap_percent'].min()),max_gap=float(rec['terminal_gap_percent'].max()))
    teacher.clear();del teacher,engine;gc.collect();torch.cuda.empty_cache()
    terminal=q['teacher_kind']==0;checkids=torch.argsort(old['terminal_gap_percent'].nan_to_num(100))[:3]
    checks=[]
    for ix in checkids.tolist():
        last,actor=int(q['last'][ix]),int(q['actor'][ix]);x,y=q['x'][ix:ix+1].cuda(),q['y'][ix:ix+1].cuda()
        tree=SharedMassTree(d,t,last,actor,depth=None,shared_calls=True);eng=TerminalEngine(tree,1)
        got=eng.run(x,y,512);doubletree=SharedMassTree(d.double(),t.double(),last,actor,depth=None,shared_calls=True)
        exact=doubletree.evaluate(doubletree.normalize_strategy(got['policy'].double()),x.double(),y.double())
        checks.append(dict(index=ix,last=last,old_gap=float(old['terminal_gap_percent'][ix]),
            float32_gap=float(got['gap_percent'][0]),float64_gap=float(exact['gap_percent'][0]),
            value_difference=max(float((exact['values'][s]-got['values'][s].double()).abs().max()) for s in (0,1))))
        assert float(exact['gap_percent'][0])>=-1e-8
        del eng,tree,doubletree,got,exact;gc.collect();torch.cuda.empty_cache()
    assert float(q['terminal_gap_percent'][terminal].min())>=-1e-4
    atomic_json(out/'precision_checks.json',dict(checks=checks,
        quantiles=torch.quantile(q['terminal_gap_percent'][terminal],torch.tensor([0.,.5,.9,.99,1.])).tolist()))
    replay=ProtectedReplay(40000);replay.add(pack['ordinary'],1,0);replay.add(q,1,1)
    save(out/'targets.pt',dict(**{k:v for k,v in pack.items() if k not in ('queries','replay')},queries=q,replay=replay.state_dict()))
    # Link the same captured-input file, keeping this artifact directory auditable.
    if not (out/'captured.pt').exists():os.link(source/'captured.pt',out/'captured.pt')
    before=scores(net,replay.data)
    fit=fit_weighted(net,opt,[replay.data],steps=1000,batch=1024,lr=1e-4,log=log,
        sampling_weights=replay.weights(),validation_mask=replay.data['validation'],diagnostics=True)
    after=scores(net,replay.data)
    save(out/'fitted.pt',dict(model=compact_state(net),model_config=model_config,optimizer=opt.state_dict()))
    result=dict(seconds=time.perf_counter()-start,labels=summary(q),float64_checks=checks,fit=fit,before=before,after=after,
        terminal_gap_quantiles_percent=torch.quantile(q['terminal_gap_percent'][terminal],torch.tensor([0.,.5,.9,.99,1.])).tolist(),
        max_label_change=max(float((q[f'v{s}'][terminal]-old[f'v{s}'][terminal]).abs().max()) for s in (0,1)),
        scope='Corrected terminal arithmetic; same captured PBSs and frozen neural teacher labels.')
    atomic_json(out/'results.json',result);log(kind='complete',checks=checks,terminal_gap_quantiles_percent=result['terminal_gap_quantiles_percent'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    try:main(a)
    except Exception:
        Path(a.out).mkdir(parents=True,exist_ok=True);atomic_json(Path(a.out)/'failed.json',dict(error=traceback.format_exc()));raise
