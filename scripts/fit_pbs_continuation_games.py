"""Matched single-M and 2x2 fits, batched across independent claim groups."""
import argparse
import time
import traceback
import torch
from scripts.pbs_continuation_study import OUT,setup,read,atomic,save,event,clean
from scripts.pbs_grouped_continuation_fit import GroupedFit,FitGraph
from scripts.collect_pbs_continuation_games import CLAIMS


def data_tensors(d,rows):
    x=torch.stack([r['x'] for r in rows]).to(d);y=torch.stack([r['y'] for r in rows]).to(d)
    target=torch.stack([torch.cat((r['v0'],r['v1'])) for r in rows]).to(d)
    m0=y@d.T;m1=x@d;joint=(x*m0).sum(1,keepdim=True)
    assert bool((joint>0).all())
    posterior=torch.cat((x*m0,y*m1),1)/joint/2
    support=torch.cat((m0>1e-30,m1>1e-30),1)
    uniform=torch.cat(((m0>1e-30)/(m0>1e-30).sum(1,keepdim=True),(m1>1e-30)/(m1>1e-30).sum(1,keepdim=True)),1)/2
    assert bool(torch.isfinite(target).all())
    return dict(x=x,y=y,target=target,weights=.5*uniform+.5*posterior,posterior=posterior,support=support)

@torch.no_grad()
def metrics(model,data,updates=64):
    pred,info=model.predict(data['x'],data['y'],updates=updates,details=True)
    err=(pred-data['target']).square()
    weighted=(err*data['posterior']).sum(-1).mean(1).sqrt()
    fit=(err*data['weights']).sum(-1).mean(1).sqrt()
    heads=(err*data['posterior']).view(model.g,-1,2,model.h).sum(-1).mean(1).mul(2).sqrt()
    return [dict(weighted_rmse=float(weighted[i]),fit_rmse=float(fit[i]),actor_rmse=float(heads[i,0]),
        other_rmse=float(heads[i,1]),inner_gap_mean=float(info['gap'][i].mean())) for i in range(model.g)]

def stack_data(parts):return {k:torch.stack([p[k] for p in parts]) for k in parts[0]}

def benchmark():
    from scripts.pbs_small_continuation_game import SmallContinuationGame
    d,t,c,original=setup();base=(original.call_utility+original.correction).clamp(-1,1).detach()
    torch.manual_seed(2611262301);claims=[8,26,48]
    model=GroupedFit(d,t,base,claims,'game');x=torch.rand(3,16,len(d),device=d.device);x/=x.sum(-1,keepdim=True)
    y=torch.rand_like(x);y/=y.sum(-1,keepdim=True)
    pred=model.predict(x,y);error=[]
    for i,claim in enumerate(claims):
        single=SmallContinuationGame(d,t,base[claim],claim,updates=64)
        with torch.no_grad():single.experts.copy_(model.experts[i])
        q=single.predict(torch.full((16,),claim,device=d.device),x[i],y[i],torch.zeros(16,device=d.device,dtype=torch.long))
        torch.testing.assert_close(pred[i],q,atol=5e-6,rtol=5e-5);error.append(float((pred[i]-q).detach().abs().max()))
        single.clear();del single,q
    pred.sum().backward();assert bool(torch.isfinite(model.experts.grad).all())
    del pred,model;clean();timings=[]
    for kind in ('dense','game'):
        for group in (1,4,8,16,32,64):
            claims=CLAIMS[:group];parts=[]
            for claim in claims:
                xx=torch.rand(128,len(d),device=d.device);yy=torch.rand_like(xx);xx/=xx.sum(1,keepdim=True);yy/=yy.sum(1,keepdim=True)
                with torch.no_grad():target=original.predict(torch.full((128,),claim,device=d.device),xx,yy,torch.zeros(128,device=d.device,dtype=torch.long))
                mass0=yy@d.T;mass1=xx@d;joint=(xx*mass0).sum(1,keepdim=True)
                post=torch.cat((xx*mass0,yy*mass1),1)/joint/2
                parts.append(dict(x=xx,y=yy,target=target,weights=.5*post+.5/(2*len(d)),posterior=post,support=torch.ones_like(target,dtype=torch.bool)))
            data=stack_data(parts);model=GroupedFit(d,t,base,claims,kind);start=time.perf_counter()
            fit=FitGraph(model,data,graph=True);torch.cuda.synchronize();compile_s=time.perf_counter()-start
            fit.advance(20);torch.cuda.synchronize();start=time.perf_counter();fit.advance(200);torch.cuda.synchronize()
            row=dict(kind=kind,claim_groups=group,seconds_per_update=(time.perf_counter()-start)/200,compile_seconds=compile_s,
                loss=float(fit.loss.mean()),peak_gib=torch.cuda.max_memory_allocated()/2**30)
            assert bool(torch.isfinite(model.experts).all() and torch.isfinite(fit.loss).all())
            timings.append(row);atomic(OUT/'fit_benchmark.json',dict(parity_max=max(error),timing=timings));event(stage='fit_benchmark',**row)
            fit.close();del model,fit,data,parts;clean()

def fit_group(kind,count,claims,steps,checkpoint_every=2000):
    d,t,c,original=setup();base=(original.call_utility+original.correction).clamp(-1,1).detach()
    train=[];valid=[];test=[]
    for claim in claims:
        folder=OUT/f'data/c{claim:02d}/labels'
        def rows(family):return [torch.load(p,map_location='cpu',weights_only=False) for p in sorted(folder.glob(f'{family}_*.pt'))]
        rr=rows('train')[:count];assert len(rr)==count
        train.append(data_tensors(d,rr));valid.append(data_tensors(d,rows('valid')))
        test.append(rows('test'))
    train=stack_data(train);valid=stack_data(valid)
    torch.manual_seed(2611262300+claims[0]);model=GroupedFit(d,t,base,claims,kind);graph=FitGraph(model,train)
    folder=OUT/f'fit{count}/{kind}';state_path=folder/'active_group.pt';curve_path=folder/f'group_{claims[0]:02d}.json'
    curve=[];best=[None for _ in claims];best_values=model.experts.detach().clone();start_step=0;previous_seconds=0.
    if state_path.exists():
        state=torch.load(state_path,map_location=d.device,weights_only=False)
        if state['claims']!=claims:
            assert (folder/f"group_{state['claims'][0]:02d}_complete.json").exists(), 'Cannot replace unfinished group checkpoint'
            state=None
    else:state=None
    if state is not None:
        with torch.no_grad():model.experts.copy_(state['current'])
        # Keep captured optimizer buffers: copy their contents, not replacement.
        dst=graph.opt.state[model.experts]
        for name,value in state['optimizer'].items():dst[name].copy_(value)
        if 'cuda_rng' in state:torch.cuda.set_rng_state(state['cuda_rng'].cpu())
        start_step=state['step'];best=state['best'];best_values.copy_(state['selected']);curve=read(curve_path).get('curve',[]);previous_seconds=state.get('seconds',0)
    began=time.perf_counter()
    def publish(step):
        nonlocal best
        score=metrics(model,valid);training=metrics(model,train)
        for i,row in enumerate(score):
            if best[i] is None or row['weighted_rmse']<best[i]['metrics']['weighted_rmse']:
                best[i]=dict(step=step,metrics=row);best_values[i].copy_(model.experts[i].detach())
        row=dict(step=step,seconds=previous_seconds+time.perf_counter()-began,validation=score,training=training);curve.append(row)
        save(state_path,dict(claims=claims,step=step,current=model.experts.detach().cpu(),selected=best_values.cpu(),best=best,
            optimizer={k:v.cpu() for k,v in graph.opt.state[model.experts].items()},cuda_rng=torch.cuda.get_rng_state(),seconds=row['seconds']))
        atomic(curve_path,dict(claims=claims,kind=kind,count=count,curve=curve,best=best))
        event(stage='fitting',arm=kind,train_per_claim=count,claims=claims,update=step,updates=steps,
              validation_rmse=sum(r['weighted_rmse'] for r in score)/len(score),seconds=row['seconds'])
    if not start_step:publish(0)
    for step in range(start_step,steps,250):
        graph.advance(min(250,steps-step));done=min(steps,step+250)
        if not bool(torch.isfinite(graph.loss).all()):raise RuntimeError('Nonfinite fitting loss')
        if done%checkpoint_every==0 or done==steps:publish(done)
        else:event(stage='fitting',arm=kind,train_per_claim=count,claims=claims,update=done,updates=steps,
            loss=float(graph.loss.mean()),seconds=previous_seconds+time.perf_counter()-began)
    graph.close()
    with torch.no_grad():model.experts.copy_(best_values)
    selected=metrics(model,valid,updates=256)
    for i,claim in enumerate(claims):
        test_score=None
        if test[i]:
            single=GroupedFit(d,t,base,[claim],kind)
            with torch.no_grad():single.experts.copy_(best_values[i:i+1])
            test_score=metrics(single,stack_data([data_tensors(d,test[i])]),updates=256)[0];del single
        save(folder/f'claim_{claim:02d}.pt',dict(claim=claim,kind=kind,count=count,experts=best_values[i].cpu(),best=best[i],validation_256=selected[i],test=test_score))
    atomic(folder/f'group_{claims[0]:02d}_complete.json',dict(claims=claims,steps=steps,selected=best,validation_256=selected))

def run(kind,count,steps=None,only_claim=None):
    rows=[r for r in read(OUT/'fit_benchmark.json')['timing'] if r['kind']==kind]
    groups=min(rows,key=lambda r:r['seconds_per_update']/r['claim_groups'])['claim_groups']
    claims=CLAIMS if only_claim is None else [only_claim];steps=steps or (8000 if count==128 else 32000)
    for start in range(0,len(claims),groups):
        cc=claims[start:start+groups];receipt=OUT/f'fit{count}/{kind}/group_{cc[0]:02d}_complete.json'
        if receipt.exists() and read(receipt)['steps']>=steps:continue
        fit_group(kind,count,cc,steps);clean()
    d,t,c,original=setup();base=(original.call_utility+original.correction).clamp(-1,1).detach().cpu()
    allm=base[:,None,None].expand(-1,2 if kind=='game' else 1,2 if kind=='game' else 1,-1,-1).clone()
    for claim in claims:allm[claim]=torch.load(OUT/f'fit{count}/{kind}/claim_{claim:02d}.pt',map_location='cpu',weights_only=False)['experts']
    save(OUT/f'fit{count}/{kind}/model.pt',dict(kind=kind,count=count,experts=allm,claims=claims,steps=steps))
    event(stage='fit_complete',arm=kind,train_per_claim=count,claims=len(claims),updates=steps)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--benchmark',action='store_true');p.add_argument('--arm',choices=['dense','game'],default='game');p.add_argument('--train',type=int,default=128);p.add_argument('--steps',type=int);p.add_argument('--claim',type=int);a=p.parse_args()
    try:
        if a.benchmark:benchmark()
        else:run(a.arm,a.train,a.steps,a.claim)
    except BaseException:event(stage='failed',error=traceback.format_exc());raise
