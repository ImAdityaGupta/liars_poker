"""Finite GPU collection/teacher/fitting pilot; no production learner mutation."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,json,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model,compact_state
from scripts.pbs_selective_search import SelectiveSearch
from scripts.pbs_broad_collection import collect
from scripts.pbs_protected_supervision import ProtectedCapture,ProtectedReplay,QueryTeacher,label_protected,summary
from scripts.pbs55_weighted_learning import fit_weighted,hand_weights
from scripts.run_pbs30 import atomic_json,save


@torch.no_grad()
def scores(net,data):
    out={};device=net.deal.device
    errors=[]
    for begin in range(0,len(data['last']),1024):
        s=slice(begin,begin+1024);x,y=data['x'][s].to(device),data['y'][s].to(device)
        pred=net(data['last'][s].to(device),x,y,data['actor'][s].to(device));weights=hand_weights(net.deal,x,y)
        errors.append(sum(((pred[i]-data[f'v{i}'][s].to(device))**2*weights[i]).sum(-1) for i in (0,1)).cpu()/2)
    err=torch.cat(errors)
    for split in ('train','heldout'):
        mask=data['validation'] if split=='heldout' else ~data['validation']
        for source in (0,1):
            for s in range(3):
                m=mask&(data['source']==source)&(data['stratum']==s)
                if bool(m.any()):out[f'{split}/source{source}/stratum{s}']=dict(rows=int(m.sum()),rmse=float(err[m].mean().sqrt()))
    return out


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source=Path('artifacts/pbs_strong_B_20261112');assert (source/'PAUSE').exists()
    torch.set_num_threads(1);torch.manual_seed(a.seed);torch.use_deterministic_algorithms(True)
    # Keep B12 arithmetic for neural-backed search, isolate supervision change.
    torch.set_float32_matmul_precision('high')
    started=time.perf_counter()
    def log(**kw):
        event=dict(**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),elapsed=time.perf_counter()-started)
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    state=torch.load(source/'checkpoint.pt',map_location='cpu',weights_only=False,mmap=True)
    d,t,c=game55('cuda');net=make_model(d,t,c,state['model_config'],state['model']).eval()
    opt=torch.optim.Adam(net.parameters(),lr=1e-4);opt.load_state_dict(state['optimizer'])
    model_config=state['model_config'];source_round=state['active']['round'];del state
    cap=ProtectedCapture(d.device,a.seed+1,capacity=16000,captures=16)
    engine=SelectiveSearch(d,t,net,refresh=4,capture=cap,batches=(8,32,128),adaptive=True,
        deep_updates=max(a.updates,a.teacher_updates),opening_updates=a.opening_updates,chunk=16384,
        proposal_path='artifacts/reference_hybrid152k/average_policy',stable_numerics=False)
    log(kind='collection_start',source_round=source_round,config=vars(a),numerics='historical B12 high/float32; stable terminal solver')
    fresh,col=collect(engine,a.episodes,a.updates,log,opening_updates=a.opening_updates)
    queries=cap.finish();cap.enabled=False;engine.clear()
    save(out/'captured.pt',dict(ordinary=fresh,queries=queries,collection=col,source_round=source_round))
    log(kind='capture_complete',ordinary_rows=len(fresh['last']),captured=cap.seen,
        seen_by_stratum=dict(cap.seen_by_stratum),retained=summary(queries))
    teacher=QueryTeacher(engine,updates=a.teacher_updates,terminal_updates=512,terminal_cutoff=12)
    labelled,ls=label_protected(teacher,queries,log,seconds=a.teacher_seconds,max_rows=a.max_labels,seed=a.seed+2)
    teacher.clear();gc.collect();torch.cuda.empty_cache()
    if labelled is None:raise RuntimeError('No query targets produced')
    replay=ProtectedReplay(capacity=40000);replay.add(fresh,1,0);replay.add(labelled,1,1)
    save(out/'targets.pt',dict(ordinary=fresh,queries=labelled,stats=ls,replay=replay.state_dict(),model_config=model_config,source_round=source_round))
    before=scores(net,replay.data);log(kind='fit_start_by_source',scores=before,labelling=ls)
    fit=fit_weighted(net,opt,[replay.data],steps=a.fit_steps,batch=1024,lr=1e-4,log=log,
        sampling_weights=replay.weights(),validation_mask=replay.data['validation'],diagnostics=True)
    after=scores(net,replay.data)
    terminal=labelled['teacher_kind']==0
    gaps=labelled['terminal_gap_percent'][terminal]
    result=dict(collection=col,capture=summary(queries),captured=cap.seen,seen_by_stratum=dict(cap.seen_by_stratum),
        labelling=ls,fit=fit,before=before,after=after,
        terminal=dict(rows=int(terminal.sum()),max_gap_percent=float(gaps.max()) if len(gaps) else None,
                      median_gap_percent=float(gaps.median()) if len(gaps) else None),
        seconds=time.perf_counter()-started,source_round=source_round,config=vars(a),
        scope='Fresh B12 collection/target/fit pilot; no whole-game strength evaluation or production resume.')
    save(out/'fitted.pt',dict(model=compact_state(net),model_config=model_config,optimizer=opt.state_dict()))
    atomic_json(out/'results.json',result);log(kind='complete',seconds=result['seconds'],terminal=result['terminal'],after=after)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--episodes',type=int,default=512)
    p.add_argument('--updates',type=int,default=128);p.add_argument('--opening-updates',type=int,default=128)
    p.add_argument('--teacher-updates',type=int,default=512);p.add_argument('--teacher-seconds',type=float,default=180)
    p.add_argument('--max-labels',type=int,default=2048);p.add_argument('--fit-steps',type=int,default=1000)
    p.add_argument('--seed',type=int,default=8111461);a=p.parse_args()
    try:main(a)
    except Exception:
        Path(a.out).mkdir(parents=True,exist_ok=True);atomic_json(Path(a.out)/'failed.json',dict(error=traceback.format_exc()));raise
