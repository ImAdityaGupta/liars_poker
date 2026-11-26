"""Finite GPU screen of saved PBS labels; never plays or labels new games.

All cold candidates use the same grouped split. Scalar regressors sample
hands with the same 90% posterior / 10% counterfactual weighting used by the
vector models. Test metrics always integrate all hands, separately per PBS.
"""
import argparse
import copy
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
from scripts.pbs55_runtime import game55
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs55_bounded_value import bounded_heads
from scripts.pbs55_weighted_learning import hand_weights
from scripts.pbs_pipeline_research import canonical_keys
from scripts.pbs_representation import descriptors
from scripts.run_pbs30 import atomic_json


def feature_indices(k,h,mode):
    keep=torch.ones(k+3+6*h+54,dtype=torch.bool)
    if mode=='factors_only':keep[k+3+2*h+54:k+3+4*h+54]=False
    elif mode=='marginals_only':keep[k+3:k+3+2*h]=False
    elif mode!='both':raise ValueError(mode)
    return keep.nonzero().flatten()


def select_groups(data,sizes,seed):
    """Original validation groups remain outside fitting, including duplicates."""
    keys=canonical_keys(data);groups={}
    for i,key in enumerate(keys):
        old,held=groups.get(key,(i,False))
        if int(data['birth'][i])>int(data['birth'][old]):old=i
        groups[key]=(old,held or bool(data['validation'][i]))
    buckets=[[],[],[]]
    for key,(i,held) in groups.items():
        split=0 if not held else 1+int.from_bytes(hashlib.blake2b(key,digest_size=8,person=b'pbsfit26').digest(),'little')%2
        buckets[split].append(i)
    rng=np.random.default_rng(seed);chosen=[]
    for pool,n in zip(buckets,sizes):
        rng.shuffle(pool);chosen.append(torch.tensor(pool[:n],dtype=torch.long))
    assert all(len(ids)>=min(16,n) for ids,n in zip(chosen,sizes))
    sets=[{keys[i] for i in ids.tolist()} for ids in chosen]
    assert all(not sets[i]&sets[j] for i in range(3) for j in range(i))
    return chosen,dict(available_groups=[len(v) for v in buckets],selected=[len(v) for v in chosen],
        disjoint_groups=True,original_validation_held_out=True)


class SavedData:
    def __init__(self,data,device):
        self.z={k:v.to(device) for k,v in data.items() if k in ('last','actor','x','y','v0','v1','source','birth')}
        d,t,c=game55(device);self.base=SeatValue(d,t,c).to(device).eval();self.h=len(c);self.k=t.shape[-1]
        self.c=c;self.requirements,self.categories,*_=descriptors(c)
        fs=[];m0=[];m1=[];weights=[]
        with torch.no_grad():
            for sl in torch.arange(len(data['last']),device=device).split(512):
                f,x,y,_=self.base.features(self.z['last'][sl],self.z['x'][sl],self.z['y'][sl],self.z['actor'][sl])
                self.z['x'][sl]=x;self.z['y'][sl]=y
                a,b=self.base.marginals(x,y);m0.append(a);m1.append(b);fs.append(f)
                weights.append(torch.stack(hand_weights(d,x,y,.1),1))
        self.f=torch.cat(fs);self.m=torch.stack((torch.cat(m0),torch.cat(m1)),1)
        self.w=torch.cat(weights);self.call=self.f[:,-2*self.h:].reshape(-1,2,self.h)
        self.target=torch.stack((self.z['v0'],self.z['v1']),1)
        self.factors=torch.stack((self.z['x'],self.z['y']),1)
        assert torch.isfinite(self.f).all() and torch.isfinite(self.target).all()
        assert (self.w.sum(-1)-1).abs().max()<2e-5

    def local(self,rows,seats,hands):
        c=self.c[hands];req=self.requirements[self.z['last'][rows]+1]
        factor=self.factors[rows,seats,hands,None];m=self.m[rows,seats,hands,None]
        call=self.call[rows,seats,hands,None]
        pairs=(c>=2).sum(-1)
        return torch.cat((c/4,nn.functional.one_hot(c.long(),5).flatten(1).float(),
            req,self.categories[self.z['last'][rows]+1],(req-c/4).clamp_min(0),
            nn.functional.one_hot(seats,2).float(),(self.z['actor'][rows]==seats).float()[:,None],
            (pairs>=1).float()[:,None],(pairs>=2).float()[:,None],(c>=3).any(-1).float()[:,None],
            factor,m,torch.log1p(self.h*factor),torch.log1p(self.h*m),call),1)

    def scalar_batch(self,ids):
        rows=ids.repeat_interleave(2*self.h)
        seats=torch.arange(2,device=ids.device).repeat_interleave(self.h).repeat(len(ids))
        hands=torch.arange(self.h,device=ids.device).repeat(2*len(ids))
        return rows,seats,hands,self.local(rows,seats,hands)

    def sampled(self,ids,draws,seed):
        g=torch.Generator(device=ids.device).manual_seed(seed)
        hands=torch.multinomial(self.w[ids].reshape(-1,self.h),draws,replacement=True,generator=g).reshape(-1)
        rows=ids.repeat_interleave(2*draws)
        seats=torch.arange(2,device=ids.device).repeat_interleave(draws).repeat(len(ids))
        f=torch.cat((self.f[rows],self.local(rows,seats,hands)),1)
        y=self.target[rows,seats,hands]-self.call[rows,seats,hands]
        return f,y

    def project(self,raw,ids):
        a,b=bounded_heads(raw[:,0],raw[:,1],self.m[ids,0],self.m[ids,1])
        result=torch.stack((a,b),1)
        return torch.where((self.z['last'][ids]==self.k-1)[:,None,None],self.call[ids],result)


@torch.no_grad()
def evaluate(data,ids,predict):
    predictions=[]
    for ix in ids.split(32):predictions.append(predict(ix))
    p=torch.cat(predictions);assert torch.isfinite(p).all()
    e=(p-data.target[ids]).square()
    row=(e*data.w[ids]).sum(-1)
    posterior=(e*data.m[ids]).sum(-1)
    zero=(p*data.m[ids]).sum((1,2))
    result=dict(rmse=float(row.mean().sqrt()),seat_rmse=row.mean(0).sqrt().tolist(),
        posterior_rmse=float(posterior.mean().sqrt()),max_abs=float(p.abs().max()),zero_sum_max=float(zero.abs().max()),pbs=len(ids))
    assert result['max_abs']<=1.00001 and result['zero_sum_max']<1e-4
    for name,mask in {'query':data.z['source'][ids]==1,'selfplay':data.z['source'][ids]==0,
        'early':data.z['last'][ids]<23,'middle':(data.z['last'][ids]>=23)&(data.z['last'][ids]<46),
        'late':data.z['last'][ids]>=46,'narrow':(1/data.m[ids].square().sum(-1)).min(-1).values<8}.items():
        if mask.any():result[name]=dict(pbs=int(mask.sum()),rmse=float(row[mask].mean().sqrt()))
    return result,p.detach().cpu()


@torch.no_grad()
def latency(ids,predict):
    rows=[]
    for batch in (8,32,128):
        ii=ids[torch.arange(batch,device=ids.device)%len(ids)]
        predict(ii);torch.cuda.synchronize();start=time.perf_counter()
        for _ in range(5):predict(ii)
        torch.cuda.synchronize();elapsed=(time.perf_counter()-start)/5
        rows.append(dict(pbs=batch,milliseconds=1000*elapsed,pbs_per_second=batch/elapsed))
    return rows


def make_mlp(inputs,outputs,width=512):
    m=nn.Sequential(nn.Linear(inputs,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),
        nn.Linear(width,width),nn.SiLU(),nn.Linear(width,outputs)).cuda()
    nn.init.zeros_(m[-1].weight);nn.init.zeros_(m[-1].bias)
    return m


def fit_vector(data,train,val,mode,offset,args,log):
    torch.manual_seed(args.seed);cols=feature_indices(data.k,data.h,mode).cuda()
    net=make_mlp(len(cols),2*data.h);f=data.f[:,cols].contiguous();opt=torch.optim.Adam(net.parameters(),lr=1e-4)
    off=torch.zeros_like(data.call) if offset is None else offset
    def predict(ids):return data.project(data.call[ids]+off[ids]+net(f[ids]).reshape(-1,2,data.h),ids)
    initial,_=evaluate(data,val,predict);best=initial['rmse'];saved=copy.deepcopy(net.state_dict());best_step=0;curve=[]
    gen=torch.Generator(device='cuda').manual_seed(args.seed+11)
    draws=torch.randint(len(train),(args.steps,args.batch),device='cuda',generator=gen)
    start=time.perf_counter()
    for step in range(1,args.steps+1):
        ix=train[draws[step-1]];p=predict(ix)
        loss=((p-data.target[ix]).square()*data.w[ix]).sum(-1).mean()
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
        if step%250==0 or step==args.steps:
            result,_=evaluate(data,val,predict);elapsed=time.perf_counter()-start
            if result['rmse']<best:best=result['rmse'];saved=copy.deepcopy(net.state_dict());best_step=step
            row=dict(step=step,seconds=elapsed,rmse=result['rmse'],best_step=best_step);curve.append(row);log(kind='fit_progress',**row)
            if elapsed>=args.seconds_per_fit:break
            if step>=2000 and step-best_step>=1500:break
    net.load_state_dict(saved);net.eval()
    return predict,dict(model={k:v.cpu() for k,v in net.state_dict().items()},input_columns=cols.cpu(),
        initial_rmse=initial['rmse'],selected_step=best_step,attempted_steps=step,seconds=time.perf_counter()-start,
        curve=curve,budget_limited=step==args.steps or time.perf_counter()-start>=args.seconds_per_fit,mode=mode)


def fit_ridge(data,train_x,train_y,val,log):
    start=time.perf_counter();mean=train_x.mean(0);std=train_x.std(0).clamp_min(1e-3)
    p=train_x.shape[1]+1;gram=torch.zeros((p,p),device='cuda',dtype=torch.float64);rhs=torch.zeros(p,device='cuda',dtype=torch.float64)
    for xx,yy in zip(train_x.split(16384),train_y.split(16384)):
        q=torch.cat((torch.ones((len(xx),1),device='cuda'),(xx-mean)/std),1)
        gram+=(q.T@q).double()/len(train_x);rhs+=(q.T@yy).double()/len(train_x)
    identity=torch.eye(p,device='cuda',dtype=torch.float64);identity[0,0]=0
    trials=[];best=None
    for strength in (1e-4,1e-3,1e-2,.1,1.):
        beta=torch.linalg.solve(gram+strength*identity,rhs).float()
        coef=beta[1:]/std;intercept=beta[0]-mean@coef
        def predict(ids,coef=coef,intercept=intercept):
            rows,seats,hands,local=data.scalar_batch(ids)
            global_part=data.f[ids]@coef[:data.f.shape[1]]+intercept
            residual=global_part[:,None,None]+(local@coef[data.f.shape[1]:]).reshape(-1,2,data.h)
            return data.project(data.call[ids]+residual,ids)
        result,_=evaluate(data,val,predict);trials.append(dict(alpha=strength,rmse=result['rmse']))
        log(kind='ridge_candidate',**trials[-1])
        if best is None or result['rmse']<best[0]:best=(result['rmse'],coef.clone(),intercept.clone(),strength,predict)
    _,coef,intercept,strength,predict=best
    return predict,dict(coef=coef.cpu(),intercept=intercept.cpu(),alpha=strength,trials=trials,seconds=time.perf_counter()-start)


def fit_scalar_mlp(data,train_x,train_y,val_x,val_y,args,log):
    torch.manual_seed(args.seed);mean=train_x.mean(0);std=train_x.std(0).clamp_min(1e-3)
    net=make_mlp(train_x.shape[1],1,256);opt=torch.optim.Adam(net.parameters(),lr=1e-4)
    generator=torch.Generator(device='cuda').manual_seed(args.seed+17)
    best=float('inf');saved=None;curve=[];start=time.perf_counter();best_step=0
    for step in range(1,args.steps+1):
        ix=torch.randint(len(train_x),(2048,),generator=generator,device='cuda')
        pred=net((train_x[ix]-mean)/std).flatten();loss=(pred-train_y[ix]).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
        if step%250==0 or step==args.steps:
            with torch.no_grad():score=float((net((val_x-mean)/std).flatten()-val_y).square().mean().sqrt())
            if score<best:best=score;saved=copy.deepcopy(net.state_dict());best_step=step
            curve.append(dict(step=step,rmse=score,seconds=time.perf_counter()-start));log(kind='scalar_fit_progress',**curve[-1])
            if time.perf_counter()-start>=args.seconds_per_fit:break
    net.load_state_dict(saved);net.eval()
    def predict(ids):
        rows,seats,hands,local=data.scalar_batch(ids)
        f=torch.cat((data.f[rows],local),1)
        return data.project(data.call[ids]+net((f-mean)/std).reshape(-1,2,data.h),ids)
    return predict,dict(model={k:v.cpu() for k,v in net.state_dict().items()},mean=mean.cpu(),std=std.cpu(),
        selected_step=best_step,attempted_steps=step,curve=curve,seconds=time.perf_counter()-start)


def main(args):
    import fcntl
    torch.set_num_threads(8);torch.set_float32_matmul_precision('high')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    def log(**kw):
        event=dict(**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    assert Path('artifacts/pbs55_seat_B_20261110/PAUSE').exists()
    log(kind='preparing_saved_data');before=Path(args.source).stat();state=torch.load(args.source,map_location='cpu',weights_only=False)
    assert before.st_mtime_ns==Path(args.source).stat().st_mtime_ns
    raw=state['replay']['data'];keep=raw['birth']>0
    original_ids=keep.nonzero().flatten();raw={k:v[keep] for k,v in raw.items()}
    selected,audit=select_groups(raw,[args.train_pbs,args.validation_pbs,args.test_pbs],args.seed)
    selected_flat=torch.cat(selected);small={k:v[selected_flat] for k,v in raw.items()}
    torch.save(dict(original_indices=original_ids[selected_flat],split_sizes=[len(v) for v in selected]),out/'split.pt')
    source_model=state['model'];source_round=state['active']['round'];del raw,state;gc.collect()
    data=SavedData(small,'cuda');bounds=np.cumsum([0]+[len(v) for v in selected]);allids=torch.arange(len(selected_flat),device='cuda')
    train,val,test=[allids[bounds[i]:bounds[i+1]] for i in range(3)]
    metadata=dict(source=args.source,source_round=source_round,source_bytes=before.st_size,split=audit,
        recipe=vars(args),weighting='Equal sampled PBS; equal seats; 90% posterior + 10% counterfactual hand weight',
        caveat='Short supervised screen on saved bootstrap targets, not game strength or exploitability. Frozen B used original validation for historical selection.',
        scalar_features='Full 1602 PBS features plus seat, own hand counts, claim-relative counts and local factor/posterior/CALL values',
        vector_ablation='Only selected full input vectors removed; exact CALL, summaries, blocker arithmetic and output projection retained')
    atomic_json(out/'manifest.json',metadata);results={};started=time.perf_counter()
    def record(name,predict,fit):
        log(kind='scoring_model',model=name)
        vr,_=evaluate(data,val,predict);tr,p= evaluate(data,test,predict)
        timed=latency(test,predict)
        summary={k:v for k,v in fit.items() if k not in ('model','coef','intercept','mean','std','input_columns')}
        results[name]=dict(validation=vr,test=tr,inference=timed,fit=summary)
        torch.save(dict(fit=fit,test_predictions=p),out/(name+'.pt'))
        atomic_json(out/'results.json',dict(manifest=metadata,models=results,complete=False,seconds=time.perf_counter()-started))
        log(kind='model_complete',model=name,validation_rmse=vr['rmse'],test_rmse=tr['rmse'],fit_seconds=fit.get('seconds',0))
    record('exact_call',lambda ids:data.project(data.call[ids],ids),{})
    data.base.load_state_dict(source_model)
    record('frozen_B30',lambda ids:data.project(torch.stack(data.base.nonterminal(data.z['last'][ids],data.z['x'][ids],data.z['y'][ids],data.z['actor'][ids]),1),ids),{})
    del source_model
    for mode in ('both','factors_only','marginals_only'):
        log(kind='model_start',model='vector_mlp_'+mode)
        predictor,fit=fit_vector(data,train,val,mode,None,args,log);record('vector_mlp_'+mode,predictor,fit)
        del predictor,fit;gc.collect();torch.cuda.empty_cache()
    log(kind='sampling_shared_hand_rows')
    train_x,train_y=data.sampled(train,args.hand_draws,args.seed+21);val_x,val_y=data.sampled(val,args.hand_draws,args.seed+22)
    log(kind='sampled_hand_rows_ready',train_rows=len(train_x),features=train_x.shape[1])
    ridge,fit=fit_ridge(data,train_x,train_y,val,log);record('ridge',ridge,fit)
    coef=fit['coef'].cuda();intercept=fit['intercept'].cuda();offset=[]
    for ids in allids.split(64):
        rows,seats,hands,local=data.scalar_batch(ids)
        offset.append((data.f[ids]@coef[:data.f.shape[1]]+intercept)[:,None,None]+(local@coef[data.f.shape[1]:]).reshape(-1,2,data.h))
    offset=torch.cat(offset).detach();del ridge,fit
    log(kind='model_start',model='ridge_plus_vector_mlp')
    predictor,fit=fit_vector(data,train,val,'both',offset,args,log);record('ridge_plus_vector_mlp',predictor,fit)
    del predictor,fit,offset;gc.collect();torch.cuda.empty_cache()
    log(kind='model_start',model='scalar_mlp')
    predictor,fit=fit_scalar_mlp(data,train_x,train_y,val_x,val_y,args,log);record('scalar_mlp',predictor,fit)
    del predictor,fit;gc.collect();torch.cuda.empty_cache()
    import cupy as cp
    import xgboost as xgb
    cp.cuda.set_allocator(None)
    # CUDA arrays share PyTorch storage, avoiding repeated host transfers.
    xtrain=cp.from_dlpack(train_x);ytrain=cp.from_dlpack(train_y);xval=cp.from_dlpack(val_x);yval=cp.from_dlpack(val_y)
    log(kind='building_tree_quantiles',xgboost=xgb.__version__,cupy=cp.__version__)
    dtrain=xgb.QuantileDMatrix(xtrain,label=ytrain,max_bin=64)
    dval=xgb.QuantileDMatrix(xval,label=yval,max_bin=64,ref=dtrain)
    for depth in (4,6):
        begin=time.perf_counter()
        class StopAtBudget(xgb.callback.TrainingCallback):
            def after_iteration(self,model,epoch,evals_log):
                if epoch%25==0:log(kind='tree_fit_progress',depth=depth,trees=epoch+1,seconds=time.perf_counter()-begin)
                return time.perf_counter()-begin>=args.seconds_per_fit
        log(kind='model_start',model=f'tree_depth{depth}')
        booster=xgb.train(dict(objective='reg:squarederror',tree_method='hist',device='cuda',max_depth=depth,max_bin=64,
            eta=.06,subsample=1.,colsample_bytree=1.,reg_lambda=10.,seed=args.seed,nthread=8),dtrain,
            num_boost_round=min(400,args.steps),evals=[(dval,'validation')],early_stopping_rounds=40,verbose_eval=False,
            callbacks=[StopAtBudget()])
        selected=booster.best_iteration+1
        def predict(ids):
            rows,seats,hands,local=data.scalar_batch(ids)
            f=torch.cat((data.f[rows],local),1).contiguous()
            pred=torch.from_dlpack(booster.inplace_predict(cp.from_dlpack(f),iteration_range=(0,selected)))
            return data.project(data.call[ids]+pred.reshape(-1,2,data.h),ids)
        booster.save_model(out/f'tree_depth{depth}.ubj')
        record(f'tree_depth{depth}',predict,dict(selected_trees=selected,trained_trees=booster.num_boosted_rounds(),
            seconds=time.perf_counter()-begin,selection='Sampled-hand validation residual RMSE; full-vector test after projection'))
    atomic_json(out/'results.json',dict(manifest=metadata,models=results,complete=True,seconds=time.perf_counter()-started))
    lines=['# Saved PBS model screen','',metadata['caveat'],'',
        '| Model | Validation RMSE | Test RMSE | P1 test | P2 test | Fit minutes | 128 PBS inference, ms |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in results.items():lines.append(f"|{name}|{r['validation']['rmse']:.5f}|{r['test']['rmse']:.5f}|{r['test']['seat_rmse'][0]:.5f}|{r['test']['seat_rmse'][1]:.5f}|{r['fit'].get('seconds',0)/60:.2f}|{r['inference'][-1]['milliseconds']:.2f}|")
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    log(kind='complete',models=len(results),seconds=time.perf_counter()-started)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='artifacts/pbs55_seat_B_20261110/checkpoint.pt')
    p.add_argument('--out',default='artifacts/pbs55_saved_models_20261110')
    p.add_argument('--train-pbs',type=int,default=16384);p.add_argument('--validation-pbs',type=int,default=1024)
    p.add_argument('--test-pbs',type=int,default=2048);p.add_argument('--hand-draws',type=int,default=8)
    p.add_argument('--steps',type=int,default=8000);p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--seconds-per-fit',type=float,default=120);p.add_argument('--seed',type=int,default=8111057)
    args=p.parse_args()
    try:main(args)
    except Exception:
        import traceback
        out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
        atomic_json(out/'status.json',dict(kind='failed',error=traceback.format_exc()))
        raise
