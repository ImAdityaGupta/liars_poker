"""Finite baseline construction, matched fitting and live-search timing screen."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_continuation_baseline import BaselineValue, BaselineEngine, build_backward_baseline, posterior_values
from scripts.pbs_representation_baseline import build_baseline
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.screen_pbs_saved_models import SavedData, evaluate, select_groups
from scripts.run_pbs30 import atomic_json


@torch.no_grad()
def cache_values(data, payoff):
    parts=[]
    for ids in torch.arange(len(data.f),device='cuda').split(128):
        v=posterior_values(payoff,data.base.deal,data.z['last'][ids],data.z['x'][ids],data.z['y'][ids],data.z['actor'][ids])
        parts.append(torch.stack(v,1))
    return torch.cat(parts)


def fit(data, train, val, test, matrix, continuation, mode, seed, args, source, warm, log):
    torch.manual_seed(seed)
    d,t,c=game55('cuda')
    base=SeatValue(d,t,c).cuda()
    initial=source if warm else base.state_dict()
    net=BaselineValue(d,t,c,mode,matrix).cuda();net.import_trunk(initial)
    del base
    features=data.f if mode=='call' else torch.cat((data.f,continuation.flatten(1)),1)
    offset=continuation if mode=='replace' else data.call
    def predict(ids):return data.project(offset[ids]+net.trunk(features[ids]).reshape(-1,2,data.h),ids)
    initial_score,_=evaluate(data,val,predict)
    best=initial_score['rmse'];best_step=0;saved=copy.deepcopy(net.trunk.state_dict())
    opt=torch.optim.Adam(net.trunk.parameters(),lr=args.lr)
    steps=args.warm_steps if warm else args.steps
    gen=torch.Generator(device='cuda').manual_seed(seed+100)
    draws=torch.randint(len(train),(steps,args.batch),generator=gen,device='cuda')
    start=time.perf_counter();curve=[]
    for step in range(1,steps+1):
        ids=train[draws[step-1]];pred=predict(ids)
        loss=((pred-data.target[ids]).square()*data.w[ids]).sum(-1).mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.trunk.parameters(),5);opt.step()
        if step%500==0 or step==steps or (warm and step in (50,100,200,300)):
            result,_=evaluate(data,val,predict)
            if result['rmse']<best:
                best=result['rmse'];best_step=step;saved=copy.deepcopy(net.trunk.state_dict())
            row=dict(step=step,seconds=time.perf_counter()-start,rmse=result['rmse'],best_step=best_step)
            curve.append(row);log(kind='fit_progress',mode=mode,warm=warm,seed=seed,**row)
            if time.perf_counter()-start>=args.fit_seconds:break
            if step>=8000 and step-best_step>=6000:break
    net.trunk.load_state_dict(saved);net.eval()
    vs,_=evaluate(data,val,predict);ts,pred= evaluate(data,test,predict);train_score,_=evaluate(data,train[:2048],predict)
    report=dict(validation=vs,test=ts,train_subset=train_score,initial=initial_score,
        fit=dict(selected_step=best_step,attempted_steps=step,seconds=time.perf_counter()-start,curve=curve,
                 mode=mode,warm=warm,seed=seed,loss='weighted MSE',lr=args.lr))
    return net,report,pred


@torch.no_grad()
def search_checks(d,t,c,payoff,source,out,log,smoke=False):
    results=[];parity=[]
    # Establish algebraic parity without shape-dependent TF32 rounding first.
    # Production timing below restores the existing high-precision setting.
    torch.set_float32_matmul_precision('highest')
    # Both global actors; sparse and full ranges; leaves grouped independently
    # of direct per-PBS matrix gathering used during fitting.
    for actor in (0,1):
        net=BaselineValue(d,t,c,'augment',payoff).cuda();net.import_trunk(source)
        tree=SharedMassTree(d,t,62,actor,depth=2)
        engine=BaselineEngine(tree,net,4,values=True,graph=False,refresh=4)
        x=torch.rand(4,len(c),device='cuda');y=torch.rand_like(x)
        x[0].zero_();x[0,17]=1;y[1,:100]=0
        engine.run(x,y,16)
        rx=torch.rand_like(engine.raw_cache[0][:,:len(c)]);ry=torch.rand_like(rx)
        rx[0].zero_();rx[0,17]=1
        engine.refresh_now=True
        actual=engine.direct_values((rx,ry),0)
        expected=net.counterfactual(engine.leaf_last,rx,ry,actor)
        error=max(float((a-b).abs().max()) for a,b in zip(actual,expected))
        assert error<1e-7,error
        eager=engine.run(x,y,32)['values']
        graph=BaselineEngine(tree,net,4,values=True,graph=True,refresh=4)
        captured=graph.run(x,y,32)['values']
        error_graph=max(float((a-b).abs().max()) for a,b in zip(eager,captured))
        assert error_graph<2e-3,error_graph
        always=BaselineEngine(tree,net,4,values=True,graph=True,refresh=4,aux_input_refresh_only=False)
        ref=always.run(x,y,32)['values']
        optimization_error=max(float((a-b).abs().max()) for a,b in zip(ref,captured))
        assert optimization_error<1e-6,optimization_error
        parity.append(dict(actor=actor,grouped_cf_error=error,graph_value_error=error_graph,
                           skipped_aux_input_error=optimization_error))
        del always,graph,engine,tree,net;gc.collect();torch.cuda.empty_cache()
    atomic_json(out/'checks.json',dict(parity=parity))
    torch.set_float32_matmul_precision('high')
    for last,batch in ((50,16),) if smoke else ((-1,8),(24,16),(50,128)):
        torch.manual_seed(622+last)
        x=torch.rand(batch,len(c),device='cuda');y=torch.rand_like(x)
        for mode in ('call','augment','replace'):
            net=BaselineValue(d,t,c,mode,payoff).cuda();net.import_trunk(source)
            tree=SharedMassTree(d,t,last,0,depth=2)
            log(kind='search_timing_start',last=last,batch=batch,mode=mode)
            engine=BaselineEngine(tree,net,batch,values=True,graph=True,refresh=4)
            engine.run(x,y,16);torch.cuda.synchronize()
            timings=[]
            for _ in range(2 if smoke else 3):
                begin=time.perf_counter();engine.run(x,y,32 if smoke else 256);torch.cuda.synchronize()
                timings.append(time.perf_counter()-begin)
            row=dict(last=last,batch=batch,mode=mode,updates=32 if smoke else 256,seconds=timings,
                     median_seconds=sorted(timings)[len(timings)//2])
            results.append(row);log(kind='search_timing_complete',**row)
            atomic_json(out/'search_timings.json',dict(timings=results,checks=parity))
            del engine,tree,net;gc.collect();torch.cuda.empty_cache()
    return results


def main(args):
    import fcntl
    torch.set_num_threads(8);torch.set_float32_matmul_precision('high')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    assert Path('artifacts/pbs55_seat_B_20261110/PAUSE').exists()
    def log(**kw):
        event=dict(**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    start=time.perf_counter();d,t,c=game55('cuda')
    torch.manual_seed(8111041)
    matrices={}
    for name,builder in (('old',build_baseline),('backward',build_backward_baseline)):
        path=Path(args.baseline_cache or out)/(name+'_baseline.pt')
        if path.exists():value=torch.load(path,map_location='cpu',weights_only=False)
        else:
            log(kind='constructing_baseline',baseline=name)
            value=builder(d,t,c,updates=args.baseline_updates,log=log);torch.save(value,path)
        matrices[name]=value['payoff'].cuda()
        log(kind='baseline_ready',baseline=name,seconds=value['seconds'],bytes=value['payoff'].numel()*4)
    source_path=Path(args.source);stat=source_path.stat()
    state=torch.load(source_path,map_location='cpu',weights_only=False)
    assert source_path.stat().st_mtime_ns==stat.st_mtime_ns
    split=torch.load(args.split,map_location='cpu',weights_only=False)
    sizes=split['split_sizes'];indices=split['original_indices']
    if args.all_training:
        full=state['replay']['data'];good=(full['birth']>0).nonzero().flatten()
        grouped={k:v[good] for k,v in full.items()}
        selected,audit=select_groups(grouped,[10**9,0,0],8111057)
        all_train=good[selected[0]]
        held=indices[sizes[0]:]
        assert not set(all_train.tolist()) & set(held.tolist())
        indices=torch.cat((all_train,held));sizes=[len(all_train),sizes[1],sizes[2]]
        log(kind='full_training_groups',train=sizes[0],validation=sizes[1],test=sizes[2])
        del grouped,full,good,all_train,held
    if args.smoke:
        borders=[0,sizes[0],sizes[0]+sizes[1]]
        indices=torch.cat([indices[b:b+32] for b in borders]);sizes=[32,32,32]
    raw={k:v[indices] for k,v in state['replay']['data'].items()}
    torch.save(dict(original_indices=indices,split_sizes=sizes),out/'split.pt')
    source=state['model'];source_round=state['active']['round'];del state;gc.collect()
    data=SavedData(raw,'cuda');train,val,test=torch.arange(len(indices),device='cuda').split(sizes)
    manifest=dict(source=args.source,source_round=source_round,split=args.split,sizes=sizes,
        recipe=vars(args),targets='unchanged saved B30 bootstrap labels',
        weighting='equal PBS and seats; 90% posterior + 10% counterfactual coverage',
        caveat='Single grouped split; warm B30 used original held-out set historically; not game strength.')
    atomic_json(out/'manifest.json',manifest)
    cached={k:cache_values(data,v) for k,v in matrices.items()}
    report=dict(manifest=manifest,initial={},models={},complete=False)
    for name,v in dict(call=data.call,**cached).items():
        report['initial'][name]=evaluate(data,test,lambda ids,v=v:data.project(v[ids],ids))[0]
    log(kind='initial_baselines',rmse={k:v['rmse'] for k,v in report['initial'].items()})
    if not args.skip_search_checks:
        search_checks(d,t,c,matrices['backward'],source,out,log,args.smoke)
    if args.only_timing:
        log(kind='complete',seconds=time.perf_counter()-start,timing_only=True)
        return
    configs=[('call','call','backward'),('old_replace','replace','old'),
             ('backward_replace','replace','backward'),('backward_augment','augment','backward')]
    if args.configs:configs=[item for item in configs if item[0] in args.configs]
    warm_modes=(True,) if args.warm_only else ((False,) if args.cold_only else (False,True))
    for warm in warm_modes:
        for seed in args.seeds:
            for name,mode,baseline in configs:
                if warm and mode=='replace':continue
                key=('warm_' if warm else 'cold_')+name+'_s'+str(seed)
                log(kind='fit_start',model=key)
                initial=source
                if args.resume_fits:
                    assert warm
                    initial_path=Path(args.resume_fits)/('cold_'+name+'_s'+str(seed)+'.pt')
                    initial=torch.load(initial_path,map_location='cpu',weights_only=False)['trunk']
                net,result,pred=fit(data,train,val,test,matrices[baseline],cached[baseline],mode,seed,args,initial,warm,log)
                if args.resume_fits:
                    result['initial_fit']=str(initial_path)
                    result['optimizer_note']='Fresh Adam at matched reduced LR; weights from selected full-data fit. Not an optimizer-state resume.'
                result['baseline']=baseline;report['models'][key]=result
                torch.save(dict(trunk={k:v.cpu() for k,v in net.trunk.state_dict().items()},mode=mode,
                    baseline=baseline,result=result,test_predictions=pred),out/(key+'.pt'))
                atomic_json(out/'results.json',report)
                log(kind='fit_complete',model=key,validation=result['validation']['rmse'],test=result['test']['rmse'],
                    seconds=result['fit']['seconds'],selected_step=result['fit']['selected_step'])
                del net,pred,result;gc.collect();torch.cuda.empty_cache()
    assert source_path.stat().st_mtime_ns==stat.st_mtime_ns
    report.update(complete=True,seconds=time.perf_counter()-start)
    atomic_json(out/'results.json',report);log(kind='complete',seconds=report['seconds'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='artifacts/pbs55_seat_B_20261110/checkpoint.pt')
    p.add_argument('--split',default='artifacts/pbs55_saved_models_20261110/split.pt')
    p.add_argument('--out',default='artifacts/pbs55_baselines_20261110')
    p.add_argument('--steps',type=int,default=24000);p.add_argument('--warm-steps',type=int,default=8000)
    p.add_argument('--baseline-updates',type=int,default=512);p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--seeds',type=int,nargs='+',default=[811111,811112])
    p.add_argument('--fit-seconds',type=float,default=240);p.add_argument('--smoke',action='store_true')
    p.add_argument('--baseline-cache');p.add_argument('--only-timing',action='store_true')
    p.add_argument('--all-training',action='store_true');p.add_argument('--cold-only',action='store_true')
    p.add_argument('--warm-only',action='store_true')
    p.add_argument('--resume-fits');p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--skip-search-checks',action='store_true')
    p.add_argument('--configs',nargs='+',choices=['call','old_replace','backward_replace','backward_augment'])
    args=p.parse_args()
    try:main(args)
    except Exception:
        import traceback
        Path(args.out).mkdir(parents=True,exist_ok=True)
        atomic_json(Path(args.out)/'status.json',dict(kind='failed',error=traceback.format_exc()))
        raise
