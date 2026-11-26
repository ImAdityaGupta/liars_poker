"""Matched warm refits and independent public-history tests for ply-4 study."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import copy
import fcntl
import gc
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model, compact_state
from scripts.pbs55_query_learning import Replay, FIELDS
from scripts.pbs_protected_supervision import histories
from scripts.pbs55_weighted_learning import fit_weighted, hand_weights
from scripts.pbs_ply4_study_analysis import public_fold, fresh_weights, arm_weights
from scripts.run_pbs30 import atomic_json, save


@torch.no_grad()
def evaluate(net, data, mask):
    ids = mask.nonzero().flatten()
    metrics = []
    for ix in ids.split(1024):
        x, y = (data[k][ix].cuda() for k in ('x','y'))
        last, actor = data['last'][ix].cuda(), data['actor'][ix].cuda()
        pred = net(last,x,y,actor)
        w = hand_weights(net.deal,x,y)
        e = torch.stack([((pred[s]-data[f'v{s}'][ix].cuda()).square()*w[s]).sum(1) for s in (0,1)],1)
        call = net.call_values(last,x,y,actor)
        shortfall = sum(((call[s]-pred[s]).clamp_min(0)*w[s]).sum(1)*(actor==s) for s in (0,1))
        teacher_shortfall = sum(((call[s]-data[f'v{s}'][ix].cuda()).clamp_min(0)*w[s]).sum(1)*(actor==s) for s in (0,1))
        metrics.append(torch.cat((e,shortfall[:,None],teacher_shortfall[:,None]),1).cpu())
    values = torch.cat(metrics)
    report = {}
    groups = {'all':torch.ones(len(ids),dtype=torch.bool)}
    for origin in (0,1):
        base = data['is_fresh'][ids] == bool(origin)
        groups[f'fresh{origin}'] = base
        for p in (4,6,8,10,12):
            groups[f'fresh{origin}/ply{p}'] = base & (data['ply'][ids] == p)
    for z in range(4):
        groups[f'fresh1/zone{z}'] = data['is_fresh'][ids] & (data['zone'][ids] == z)
    for kind in (0,1):
        groups[f'fresh1/kind{kind}'] = data['is_fresh'][ids] & (data['query_kind'][ids] == kind)
    for label, take in groups.items():
        if not bool(take.any()):
            continue
        v = values[take]
        report[label] = dict(rows=len(v), rmse=float(v[:,:2].mean().sqrt()),
            seat_rmse=v[:,:2].mean(0).sqrt().tolist(),
            median_pbs_rmse=float(v[:,:2].mean(1).sqrt().median()),
            p90_pbs_rmse=float(torch.quantile(v[:,:2].mean(1).sqrt(),.9)),
            call_shortfall=float(v[:,2].mean()), teacher_call_shortfall=float(v[:,3].mean()))
    return report, dict(ids=ids,metrics=values)


def main(a):
    out = Path(a.out)
    lock = Path('artifacts/pbs_dual_gpu.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    began = time.perf_counter()
    def log(**kw):
        event = dict(**kw,elapsed=time.perf_counter()-began,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'fit_status.json',event)
        with (out/'fit_events.jsonl').open('a') as f:
            f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    state = torch.load('artifacts/pbs_strong_B_20261112/checkpoint.pt',map_location='cpu',weights_only=False,mmap=True)
    rp = Replay(capacity=state['replay']['capacity'],recent=state['replay']['recent'])
    rp.load_state_dict(state['replay'])
    old = rp.data
    new = torch.load(out/'targets.pt',map_location='cpu',weights_only=False)['queries']
    nold, nnew = len(old['last']),len(new['last'])
    data = {k:torch.cat((old[k],new[k])) for k in FIELDS+('history_lo','history_hi')}
    data['is_fresh'] = torch.arange(nold+nnew) >= nold
    data['ply'] = torch.tensor([h.bit_count() for h in histories(data)])
    data['zone'] = torch.cat((torch.full((nold,),-1),new['zone']))
    data['query_kind'] = torch.cat((torch.full((nold,),-1),new['query_kind']))
    folds = public_fold(data['history_lo'],data['history_hi'])
    calibration = (folds==0) & (data['ply']>0)
    test = (folds==1) & (data['ply']>0)
    train = ~(calibration|test) & (data['ply']>0)
    assert int((test & data['is_fresh']).sum()) >= 20
    assert int((calibration & data['is_fresh']).sum()) >= 20
    # The final test is never passed to the fitter or checkpoint selector.
    used = (train|calibration).nonzero().flatten()
    fitting = {k:v[used] for k,v in data.items()}
    base = torch.cat((rp.weights(state['active']['round']),torch.zeros(nnew)))
    fresh = fresh_weights(data,train & data['is_fresh']) + fresh_weights(data,calibration & data['is_fresh'])
    d,t,c = game55('cuda')
    net = make_model(d,t,c,state['model_config'],state['model']).eval()
    baseline, errors = evaluate(net,data,test)
    save(out/'baseline_errors.pt',errors)
    result = dict(baseline=baseline, arms={}, split=dict(train=int(train.sum()),calibration=int(calibration.sum()),test=int(test.sum()),
        new_train=int((train & data['is_fresh']).sum()),new_calibration=int((calibration & data['is_fresh']).sum()),new_test=int((test & data['is_fresh']).sum())),
        note='Fresh public-history test never used for fit/selection; original B12 may have seen old PBSs. Frozen approximate teachers are not a game-strength oracle.')
    atomic_json(out/'fit_results.json',result)
    del net
    tasks=[dict(seed=s,arm=arm,lr=1e-4,loss='huber',fraction=.5,key=f'{arm}_{s}')
           for s in (141830,141831) for arm in ('historical_refit','historical_ply4_boost','fresh_ply4')]
    if a.gentle:
        tasks=[dict(seed=s,arm='fresh_ply4',lr=lr,loss=loss,fraction=fraction,
                    key=f'fresh_f{fraction}_lr{lr}_{loss}_{s}')
               for s in (141830,141831) for lr in (1e-5,3e-5)
               for loss in ('huber','mse') for fraction in (.2,.5)]
    for task in tasks:
            seed,arm=task['seed'],task['arm']
            torch.manual_seed(seed)
            net = make_model(d,t,c,state['model_config'],state['model']).eval()
            opt = torch.optim.Adam(net.parameters(),lr=1e-4)
            opt.load_state_dict(copy.deepcopy(state['optimizer']))
            w = arm_weights(base,data['ply'],data['is_fresh'],fresh,train,calibration,arm,task['fraction'])
            assert w[test].sum() == 0
            log(kind='arm_start',task=task,ply4_training_mass=float(w[train & (data['ply']==4)].sum()))
            fit = fit_weighted(net,opt,[fitting],steps=a.steps,batch=1024,lr=task['lr'],loss_kind=task['loss'],
                log=lambda **kw:log(arm=arm,seed=seed,key=task['key'],**kw),check_every=50 if a.gentle else 200,
                sampling_weights=w[used],validation_mask=calibration[used],diagnostics=False,fresh_mask=fitting['is_fresh'])
            scored, errors = evaluate(net,data,test)
            key = task['key']
            save(out/f'{key}.pt',dict(model=compact_state(net),model_config=state['model_config'],fit=fit))
            save(out/f'{key}_errors.pt',errors)
            result['arms'][key] = dict(fit=fit,test=scored,config=task,ply4_training_mass=float(w[train & (data['ply']==4)].sum()))
            atomic_json(out/'fit_results.json',result)
            log(kind='arm_complete',arm=arm,seed=seed,selected_step=fit['selected_step'],fresh_test=scored.get('fresh1'),old_ply4=scored.get('fresh0/ply4'))
            del net,opt
            gc.collect()
            torch.cuda.empty_cache()
    result['seconds'] = time.perf_counter()-began
    atomic_json(out/'fit_results.json',result)
    log(kind='complete',seconds=result['seconds'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--launch-wait',action='store_true')
    p.add_argument('--wait',action='store_true')
    p.add_argument('--gentle',action='store_true')
    a=p.parse_args()
    if a.launch_wait:
        out=Path(a.out)
        with (out/'fit_runner.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u',__file__,'--out',str(out),'--steps',str(a.steps),'--wait']+(['--gentle'] if a.gentle else []),
                stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(out/'fit_pid.json',dict(pid=proc.pid))
        print(json.dumps(dict(pid=proc.pid)))
        raise SystemExit(0)
    try:
        if a.wait:
            until=time.monotonic()+3600
            while not (Path(a.out)/'data_results.json').exists():
                if (Path(a.out)/'failed.json').exists():
                    raise RuntimeError('Collection/teacher stage failed; not fitting incomplete data')
                if time.monotonic()>until:
                    raise TimeoutError('Data stage exceeded one-hour queue wait')
                time.sleep(10)
        main(a)
    except Exception:
        atomic_json(Path(a.out)/'fit_failed.json',dict(error=traceback.format_exc()))
        raise
