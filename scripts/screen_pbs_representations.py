"""Frozen B-target representation screen, independent held-out model selection."""
import os,sys,time,json,hashlib,gc,argparse,copy
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_representation_baseline import build_baseline
from scripts.pbs_representation_runtime import RepresentationSearch
from scripts.pbs55_query_learning import Replay,FIELDS,subset
from scripts.pbs55_weighted_learning import fit_weighted,hand_weights
from scripts.pbs_pipeline_research import canonical_keys
from scripts.run_pbs30 import save,atomic_json


@torch.no_grad()
def metrics(net,data,weights):
    records=[];counter=[];posterior=[];plain=[];zero=[];maxerr=[]
    device=net.deal.device
    for begin in range(0,len(data['last']),512):
        z={k:v[begin:begin+512].to(device) for k,v in data.items() if k in FIELDS}
        pred=net.nonterminal(z['last'],z['x'],z['y'],z['actor'])
        ww=hand_weights(net.deal,z['x'],z['y'],.1)
        cf=hand_weights(net.deal,z['x'],z['y'],1.)
        post=hand_weights(net.deal,z['x'],z['y'],0.)
        err=[(pred[s]-z[f'v{s}']).square() for s in (0,1)]
        records.append(torch.stack([(err[s]*ww[s]).sum(1) for s in (0,1)],1).cpu())
        counter.append(torch.stack([(err[s]*cf[s]).sum(1) for s in (0,1)],1).cpu())
        posterior.append(torch.stack([(err[s]*post[s]).sum(1) for s in (0,1)],1).cpu())
        plain.append(torch.stack([e.mean(1) for e in err],1).cpu())
        zero.append(sum((pred[s]*post[s]).sum(1) for s in (0,1)).abs().cpu())
        maxerr.append(max(float(p.abs().max()) for p in pred))
    arrays=dict(weighted=torch.cat(records),counterfactual=torch.cat(counter),posterior=torch.cat(posterior),uniform=torch.cat(plain))
    result={}
    masks=dict(all=torch.ones(len(weights),dtype=torch.bool),early=data['last']<23,
        middle=(data['last']>=23)&(data['last']<46),late=data['last']>=46,
        selfplay=data['source']==0,queries=data['source']==1)
    with torch.no_grad():
        narrow=[]
        for begin in range(0,len(weights),2048):
            p=hand_weights(net.deal,data['x'][begin:begin+2048].to(device),data['y'][begin:begin+2048].to(device),0.)
            narrow.append(torch.stack([1/v.square().sum(1).clamp_min(1e-30) for v in p],1).min(1).values.cpu()<8)
        masks['narrow']=torch.cat(narrow);masks['broad']=~masks['narrow']
    for name,mask in masks.items():
        if not bool(mask.any()):continue
        w=weights[mask];w=w/w.sum();row={'rows':int(mask.sum())}
        for label,e in arrays.items():
            mse=(e[mask]*w[:,None]).sum(0);row[label+'_seat_rmse']=mse.sqrt().tolist();row[label+'_rmse']=float(mse.mean().sqrt())
        result[name]=row
    result['checks']=dict(max_abs=max(maxerr),zero_sum_max=float(torch.cat(zero).max()))
    return result


@torch.no_grad()
def speed(net,data):
    rows=[];device=net.deal.device
    for batch in (128,1024,4096):
        ids=torch.arange(batch)%len(data['last']);z={k:data[k][ids].to(device) for k in ('last','actor','x','y')}
        for _ in range(3):net.nonterminal(z['last'],z['x'],z['y'],z['actor'])
        torch.cuda.synchronize();start=time.perf_counter()
        for _ in range(10):net.nonterminal(z['last'],z['x'],z['y'],z['actor'])
        torch.cuda.synchronize();seconds=(time.perf_counter()-start)/10
        rows.append(dict(batch=batch,seconds=seconds,pbs_per_second=batch/seconds))
    return rows


def prepare(source,out):
    receipt=json.loads((source.parent/'receipt.json').read_text());h=hashlib.sha256()
    with source.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    assert h.hexdigest()==receipt['sha256'],'Source transfer hash mismatch'
    state=torch.load(source,map_location='cpu',weights_only=False);replay=Replay();replay.load_state_dict(state['replay'])
    keep=replay.data['birth']>0;data=subset(replay.data,keep);weights=replay.weights(state['active']['round'])[keep];weights/=weights.sum()
    assert all(bool(torch.isfinite(data[k]).all()) for k in ('x','y','v0','v1'))
    keys=canonical_keys(data)
    test=torch.tensor([bool(v) and int.from_bytes(key,'little')%16==0 for key,v in zip(keys,data['validation'])])
    val=data['validation']&~test;train=~data['validation']
    # Existing split_mask uses this exact digest modulo8. No training/test overlap.
    assert bool(test.any()) and bool(val.any()) and bool(train.any())
    sets=[set(k for k,m in zip(keys,mask) if m) for mask in (train,val,test)]
    assert not any(sets[i]&sets[j] for i in range(3) for j in range(i))
    audit=dict(source_round=state['active']['round'],total_replay=len(keep),b_rows=int(keep.sum()),
        inherited_rows=int((~keep).sum()),train=int(train.sum()),validation=int(val.sum()),test=int(test.sum()),
        unique_groups=len(set(keys)),sha256=h.hexdigest(),target_max_abs=max(float(data[k].abs().max()) for k in ('v0','v1')))
    atomic_json(out/'data_audit.json',audit)
    return state,data,weights,train,val,test


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.use_deterministic_algorithms(True)
    def log(**kw):
        event=dict(**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    log(kind='preparing_source');state,data,weights,train,val,test=prepare(Path(a.source),out)
    d,t,c=game55('cuda');fitdata=subset(data,~test);fitweights=weights[~test];fitweights/=fitweights.sum()
    validation=val[~test];testdata=subset(data,test);testweights=weights[test];testweights/=testweights.sum()
    baselinepath=out/'restricted_baseline.pt'
    if a.baseline and not baselinepath.exists():
        log(kind='building_fixed_policy_baseline');baseline=build_baseline(d,t,c,a.baseline_updates,log);save(baselinepath,baseline)
        log(kind='baseline_complete',seconds=baseline['seconds']);del baseline;gc.collect();torch.cuda.empty_cache()
    configurations={
        'base':dict(kind='base',baseline='call'),
        'structured':dict(kind='structured',baseline='call'),
        'shared':dict(kind='shared',baseline='call'),
        'shared_deep':dict(kind='shared_deep',baseline='call'),
        'mean':dict(kind='mean',baseline='call'),
        'shared_mean':dict(kind='shared_mean',baseline='call'),
        'scaled':dict(kind='scaled',baseline='call'),
        'structured_scaled':dict(kind='structured_scaled',baseline='call'),
        'density':dict(kind='density',baseline='call'),
        'structured_density':dict(kind='structured_density',baseline='call'),
        'rational':dict(kind='rational',baseline='call'),
        'policy_base':dict(kind='base',baseline='policy'),
        'policy_structured':dict(kind='structured',baseline='policy')}
    configurations['policy_dual']=dict(kind='policy_dual',baseline='policy')
    configurations['conditional_shared']=dict(kind='conditional_shared',baseline='call')
    configurations['warm_conditional']=dict(kind='augmented_conditional',baseline='call')
    configurations['warm_conditional_low']=dict(kind='augmented_conditional',baseline='call')
    configurations['warm_augmented_density_low']=dict(kind='augmented_density',baseline='call')
    configurations.update(warm_base=dict(kind='base',baseline='call'),
        warm_structured=dict(kind='structured',baseline='call'),warm_scaled=dict(kind='pow2_scaled',baseline='call'),
        warm_augmented_density=dict(kind='augmented_density',baseline='call'))
    for seed in a.seeds:
        for name in a.candidates.split(','):
            path=out/f'{name}_s{seed}.json'
            if path.exists():continue
            torch.manual_seed(seed);conf=configurations[name];net=make_model(d,t,c,conf).eval()
            transfer_error=None;transfer_high_error=None
            if conf['baseline']=='policy':net.baseline_payoff.copy_(torch.load(baselinepath,weights_only=False,map_location='cuda')['payoff'])
            if name.startswith('warm_'):
                old={k[len('trunk.'):]:v.cuda() for k,v in state['model'].items() if k.startswith('trunk.')}
                current=net.trunk.state_dict()
                for key,value in old.items():
                    if key=='0.weight':
                        current[key].zero_();prefix=old[key].shape[1]-2*net.h
                        current[key][:,:prefix].copy_(value[:,:prefix]);current[key][:,-2*net.h:].copy_(value[:,-2*net.h:])
                        if conf['kind']=='pow2_scaled':
                            start=net.k+3;mp=start+2*net.h+54
                            scale=1<<(net.h-1).bit_length()
                            current[key][:,start:start+2*net.h]/=scale;current[key][:,mp:mp+2*net.h]/=scale
                    else:current[key].copy_(value)
                net.trunk.load_state_dict(current)
                teacher=SeatValue(d,t,c).cuda().eval();teacher.load_state_dict(state['model'])
                with torch.no_grad():
                    z={k:v[:64].cuda() for k,v in data.items() if k in FIELDS}
                    left=net.nonterminal(z['last'],z['x'],z['y'],z['actor']);right=teacher.nonterminal(z['last'],z['x'],z['y'],z['actor'])
                    transfer_high_error=max(float((u-v).abs().max()) for u,v in zip(left,right))
                    # Adding zero-weight columns changes CUDA GEMM tiling and
                    # TF32 rounding. Check the mathematical transfer in full
                    # float32 precision, then restore production precision.
                    torch.set_float32_matmul_precision('highest')
                    left=net.nonterminal(z['last'],z['x'],z['y'],z['actor']);right=teacher.nonterminal(z['last'],z['x'],z['y'],z['actor'])
                    transfer_error=max(float((u-v).abs().max()) for u,v in zip(left,right))
                    assert transfer_error<5e-5,(name,transfer_error)
                    torch.set_float32_matmul_precision('high')
                del teacher,z,left,right
            opt=torch.optim.Adam(net.parameters(),lr=a.lr);log(kind='candidate_start',candidate=name,seed=seed,config=conf)
            before=metrics(net,testdata,testweights)
            if name.startswith('warm_'):torch.manual_seed(100000+seed)
            fit=fit_weighted(net,opt,[{k:fitdata[k] for k in FIELDS}],steps=a.steps,lr=a.lr,
                sampling_weights=fitweights,validation_mask=validation,diagnostics=True,check_every=200,
                log=lambda **kw:log(candidate=name,seed=seed,**kw))
            result=dict(candidate=name,seed=seed,config=conf,fit=fit,test=metrics(net,testdata,testweights),
                initial_test=before,inference=speed(net,testdata),parameters=sum(p.numel() for p in net.parameters()),
                inputs=net.input_size,source_round=state['active']['round'],warm_transfer_max_error=transfer_error,
                warm_transfer_production_error=transfer_high_error)
            save(out/f'{name}_s{seed}.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),model_config=conf,result=result))
            atomic_json(path,result);log(kind='candidate_complete',candidate=name,seed=seed,result=result)
            rows=[json.loads(p.read_text()) for p in out.glob('*_s*.json')
                  if p.stem.rsplit('_s',1)[-1].isdigit()]
            atomic_json(out/'results.json',dict(audit=json.loads((out/'data_audit.json').read_text()),candidates=rows))
            del net,opt;gc.collect();torch.cuda.empty_cache()
    log(kind='screen_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',default='artifacts/pbs55_representation_source_20261110/checkpoint.pt')
    p.add_argument('--out',default='artifacts/pbs55_representation_screen_20261110');p.add_argument('--steps',type=int,default=16000)
    p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--seeds',nargs='+',type=int,default=[101,202])
    p.add_argument('--candidates',default='base,structured,shared,mean,shared_mean,policy_base,policy_structured')
    p.add_argument('--baseline',action='store_true');p.add_argument('--baseline-updates',type=int,default=256)
    main(p.parse_args())
