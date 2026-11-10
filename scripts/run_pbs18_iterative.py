"""Balanced exact-terminal supervision, search-range aggregation and hidden-seed BR.

This is a supervised small-game experiment. Labels always come from full terminal
solves, never from the network's own predictions. Production queues are untouched.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs18_core import Tree,ValueNet,game18,normalize
from scripts.pbs18_hidden import realization_contribution
from scripts.run_pbs18 import repeated_policy,record,write

KEYS=('last','actor','x','y','v0','v1','gap')
GROUPS=[(last,actor) for last in range(17) for actor in (0,1) if last>0 or actor==1]


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');torch.save(value,temp);temp.replace(path)


def cpu(rows):return {k:v.detach().cpu() for k,v in rows.items()}
def cat(rows):return {k:torch.cat([r[k] for r in rows]) for k in KEYS}


def broad_ranges(n,seed,reference=None,last=None,actor=None):
    """Broad, near-pure, and perturbed reference ranges; fresh deterministic RNG."""
    rng=np.random.default_rng(seed);scale=rng.choice([.25,.75,1.5,3.,6.],size=(n,1))
    out=[]
    for seat in ('x','y'):
        raw=rng.normal(size=(n,10))*scale
        value=torch.tensor(raw,dtype=torch.float32).softmax(1)
        # Some truly sparse ranges, plus broad convex blends and near-pure cases.
        sparse=torch.tensor(rng.random((n,10))>.55)
        sparse[:,0]|=~sparse.any(1)
        mask=torch.arange(n)%4==0
        value[mask]=normalize(value[mask]*sparse[mask])
        if reference is not None:
            ids=((reference['last']==last)&(reference['actor']==actor)).nonzero().flatten()
            ix=torch.arange(n)%4==1
            if len(ids) and bool(ix.any()):
                selected=ids[torch.tensor(rng.integers(len(ids),size=int(ix.sum())))]
                perturb=torch.tensor(rng.normal(size=(len(selected),10)),dtype=torch.float32).exp()
                value[ix]=normalize(reference[seat][selected]*perturb+.005)
        out.append(value)
    return out


def labels(tree,x,y,a,out,tag):
    """Solve every row; retry only unresolved roots. Never silently drop a group."""
    n=len(x);values=[torch.empty_like(x),torch.empty_like(y)];gaps=x.new_full((n,),float('inf'))
    pending=torch.arange(n,device=x.device);updates=a.teacher_updates
    # Memory budget is in public nodes times independent roots, not root count.
    batch=max(1,min(4096,a.teacher_node_budget//tree.n))
    backend=os.environ.get('PBS_TERMINAL_BACKEND','reference')
    if backend not in ('reference','hybrid-fused','fused'):raise ValueError(backend)
    use_fast=(x>0).all(1)&(y>0).all(1) if backend=='hybrid-fused' else torch.full((n,),backend=='fused',device=x.device,dtype=torch.bool)
    if backend!='reference':
        from scripts.pbs18_terminal_gpu import solve_terminal
    while len(pending):
        failed=[]
        # Optional hybrid mode preserves reference arithmetic on sparse beliefs.
        # The fully fused mode still applies the same exact gap acceptance test.
        batches=[]
        for fast in (True,False):
            selected=pending[use_fast[pending]==fast]
            batches.extend((fast,selected[begin:begin+batch]) for begin in range(0,len(selected),batch))
        processed=0
        for fast,ids in batches:
            start=time.perf_counter()
            result=solve_terminal(tree,x[ids],y[ids],updates=updates) if fast else tree.solve(x[ids],y[ids],updates=updates,graph=True)
            gaps[ids]=result['gap_percent']
            # Handwise BR values supervise zero-own-reach hands sensibly too.
            # At equilibrium their posterior-weighted sum is zero. Finite CFR
            # gives residual NashConv; symmetrically remove that small residual.
            v=[z.clone() for z in result['br_values']]
            m=[normalize(x[ids]*(y[ids]@tree.d.T)),normalize(y[ids]*(x[ids]@tree.d))]
            shift=sum((m[s]*v[s]).sum(1) for s in (0,1))/2
            v=[z-shift[:,None] for z in v]
            scale=torch.maximum(v[0].abs().amax(1),v[1].abs().amax(1)).clamp_min(1)
            for s in (0,1):values[s][ids]=v[s]/scale[:,None]
            failed.append(ids[result['gap_percent']>a.teacher_tolerance])
            processed+=len(ids)
            record(out,'label_batch',tag=tag,last=tree.last,actor=tree.actor,backend='fused' if fast else 'reference',
                   processed=processed,attempt_roots=len(pending),batch_roots=len(ids),updates=updates,
                   seconds=time.perf_counter()-start,gap_max=float(result['gap_percent'].max()))
            del result
        pending=torch.cat(failed)
        if len(pending) and updates>=a.teacher_max:
            raise RuntimeError(f'{tag}: {len(pending)} teacher roots exceed gap tolerance after {updates} updates')
        updates=min(updates*4,a.teacher_max)
    m=[normalize(x*(y@tree.d.T)),normalize(y*(x@tree.d))]
    error=sum((m[s]*values[s]).sum(1) for s in (0,1)).abs().max()
    if float(error)>2e-5:raise RuntimeError(f'Label zero-sum error {float(error)}')
    return cpu(dict(last=torch.full((n,),tree.last,device=x.device,dtype=torch.long),
                    actor=torch.full((n,),tree.actor,device=x.device,dtype=torch.long),
                    x=x,y=y,v0=values[0],v1=values[1],gap=gaps))


def label_groups(requests,folder,a,out,d,t):
    result=[]
    for j,((last,actor),(x,y)) in enumerate(requests.items()):
        path=folder/f'{last:02d}_{actor}.pt'
        if path.exists():row=torch.load(path,weights_only=True)
        else:
            tree=Tree(d,t,last,actor)
            row=labels(tree,x.cuda(),y.cuda(),a,out,str(folder.name));save(path,row)
            del tree;gc.collect();torch.cuda.empty_cache()
        result.append(row)
        record(out,'label_group_complete',stage=folder.name,groups=j+1,total_groups=len(requests),
               accepted=sum(len(r['x']) for r in result),last=last,actor=actor)
    return cat(result)


@torch.no_grad()
def metrics(net,rows):
    errors=[];hands=[];last=rows['last'].cpu()
    for start in range(0,len(last),2048):
        z={k:v[start:start+2048].cuda() for k,v in rows.items()}
        pred=net(z['last'],z['x'],z['y'],z['actor']);m=net.marginals(z['x'],z['y'])
        e=[pred[s]-z['v'+str(s)] for s in (0,1)]
        errors.append(sum((e[s].square()*m[s]).sum(1) for s in (0,1)).cpu()/2)
        hands.append(torch.cat(e,1).square().mean(1).cpu())
    e=torch.cat(errors);h=torch.cat(hands)
    return dict(weighted_rmse=float(e.mean().sqrt()),hand_rmse=float(h.mean().sqrt()),
                p90_root_rmse=float(e.sqrt().quantile(.9)),
                early_rmse=float(e[last<=5].mean().sqrt()) if bool((last<=5).any()) else None,
                by_last={str(int(k)):dict(n=int((last==k).sum()),rmse=float(e[last==k].mean().sqrt())) for k in last.unique()})


def fit(net,training,validation,a,out,round_id):
    final=out/f'round{round_id:02d}'/'model.pt';final.parent.mkdir(parents=True,exist_ok=True)
    if final.exists():
        saved=torch.load(final,map_location='cuda',weights_only=True);net.load_state_dict(saved['model']);return
    data={k:v.cuda() for k,v in training.items()};n=len(data['x'])
    group=data['last']*2+data['actor'];_,inverse,counts=group.unique(return_inverse=True,return_counts=True)
    weights=1/counts[inverse].float();best=float('inf');best_state=None
    steps=a.fit_updates if round_id==0 else a.refit_updates
    optimizer=torch.optim.Adam(net.parameters(),lr=a.lr)
    # Pre-sample all training IDs. No Python sampling or CPU transfer per update.
    ids=torch.multinomial(weights,steps*a.fit_batch,replacement=True).reshape(steps,a.fit_batch)
    start=time.perf_counter();net.train()
    for step in range(steps):
        ix=ids[step];lr=a.lr*(.1+.9*(1+math.cos(math.pi*step/steps))/2)
        for group_state in optimizer.param_groups:group_state['lr']=lr
        v=net(data['last'][ix],data['x'][ix],data['y'][ix],data['actor'][ix]);m=net.marginals(data['x'][ix],data['y'][ix])
        loss=sum(((v[s]-data['v'+str(s)][ix]).square()*(.9*m[s]+.1/10)).sum(1).mean() for s in (0,1))/2
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);optimizer.step()
        if (step+1)%500==0 or step+1==steps:
            net.eval();score=metrics(net,validation)
            if score['weighted_rmse']<best:
                best=score['weighted_rmse'];best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                save(final.with_name('best_during_fit.pt'),dict(model=best_state,round=round_id,update=step+1,metrics=score))
            record(out,'fit',round=round_id,update=step+1,total_updates=steps,train_states=n,loss=float(loss),
                   seconds=time.perf_counter()-start,validation=score)
            net.train()
    net.load_state_dict(best_state);net.eval()
    report=dict(validation=metrics(net,validation),training=metrics(net,training))
    save(final,dict(model=best_state,width=a.width,residual=True,round=round_id,metrics=report))
    write(final.with_suffix('.json'),report);record(out,'fit_complete',round=round_id,**report)
    del data,ids,optimizer;gc.collect();torch.cuda.empty_cache()


class Collector:
    """Bounded, per-seed-diversified samples from intermediate CFR leaf ranges."""
    def __init__(self,per_source=128):
        self.per_source=per_source;self.rows={};self.used={}

    def new_source(self):self.used={}

    def wants(self,tree):
        keys=[(tree.last,tree.actor)]
        if len(tree.boundary):
            keys.extend((last,(tree.actor+tree.depth)%2) for last in range(tree.last+tree.depth,17))
        return any(key in GROUPS and self.used.get(key,0)<self.per_source for key in keys)

    def observe(self,tree,reach,iteration):
        # Include the current PBS plus boundary PBSs of intermediate strategies.
        nodes=torch.cat((tree.boundary,tree.lasts.new_tensor([0])))
        lasts=tree.lasts[nodes];actors=tree.actors[nodes]
        for last,actor in set(zip(lasts.tolist(),actors.tolist())):
            key=(last,actor);room=self.per_source-self.used.get(key,0)
            if key not in GROUPS or room<=0:continue
            selected=nodes[(lasts==last)&(actors==actor)]
            x=reach[0][:,selected].reshape(-1,tree.h);y=reach[1][:,selected].reshape(-1,tree.h)
            good=(x.sum(1)>0)&(y.sum(1)>0);x=normalize(x[good]);y=normalize(y[good])
            take=min(room,32,len(x))
            if not take:continue
            ix=torch.randperm(len(x),device=x.device)[:take]
            self.rows.setdefault(key,[]).append((x[ix].cpu(),y[ix].cpu()))
            self.used[key]=self.used.get(key,0)+take

    def requests(self,count,seed,reference):
        result={};summary=[]
        for last,actor in GROUPS:
            parts=self.rows.get((last,actor),[])
            if parts:
                xy=torch.cat([torch.cat(p,1) for p in parts])
                # Deduplicate numerical copies; repeated iterates aren't new data.
                _,indices=np.unique(np.round(xy.numpy(),6),axis=0,return_index=True)
                old=(reference['last']==last)&(reference['actor']==actor)
                existing=np.round(torch.cat((reference['x'][old],reference['y'][old]),1).numpy(),6)
                seen={row.tobytes() for row in existing}
                rounded=np.round(xy.numpy(),6)
                indices=np.array([i for i in indices if rounded[i].tobytes() not in seen],dtype=np.int64)
                rng=np.random.default_rng(seed+last*3+actor);rng.shuffle(indices)
                xy=xy[torch.tensor(indices[:count])];x,y=xy[:,:10],xy[:,10:]
            else:x=y=torch.empty(0,10)
            actual=len(x);extra=broad_ranges(count-actual,seed+1000+last*3+actor,reference,last,actor)
            result[(last,actor)]=(torch.cat((x,extra[0])),torch.cat((y,extra[1])))
            summary.append(dict(last=last,actor=actor,unique_search=actual,fresh_supplement=count-actual))
        return result,summary


@torch.no_grad()
def evaluate_and_collect(net,a,out,round_id,d,t):
    folder=out/f'round{round_id:02d}';done=folder/'evaluation_complete.pt'
    if done.exists():
        state=torch.load(done,weights_only=False);collector=Collector();collector.rows=state['collected'];return collector
    tree=Tree(d,t,-1,0);x=torch.full((1,10),.1,device='cuda');total=torch.zeros_like(tree.uniform)
    collector=Collector();scores=[];first=0;checkpoint=folder/'evaluation_resume.pt'
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        total.copy_(state['total']);collector.rows=state['collected'];scores=state['scores'];first=len(scores)
    for index in range(first,a.eval_seeds):
        seed=9731+index*1009;collector.new_source();torch.manual_seed(seed);start=time.perf_counter()
        record(out,'search_seed_started',round=round_id,seed_number=index+1,total_seeds=a.eval_seeds)
        pi=repeated_policy(tree,net,x,x,updates=a.search_updates,depth=2,seed=seed,batch=2048,
                           independent_iterations=True,exact_tail=a.exact_tail,collector=collector)
        total.add_(realization_contribution(tree,pi));mixed=tree.normalize_strategy(total)
        score=tree.evaluate(mixed,x,x)
        row=dict(round=round_id,seeds=index+1,updates=a.search_updates,exact_tail=a.exact_tail,
                 gap_percent=float(score['gap_percent'][0]),p1_win=float(score['p1_win'][0]),p2_win=float(score['p2_win'][0]),
                 seconds=time.perf_counter()-start,definition='exact BR of finite independent hidden-seed mixture')
        scores.append(row);record(out,'hidden_evaluation',**row);write(folder/'evaluation.json',scores)
        save(checkpoint,dict(total=total.cpu(),scores=scores,collected=collector.rows))
    mixed=tree.normalize_strategy(total)
    save(folder/'policy.pt',dict(policy=mixed.cpu(),result=scores[-1],seed_count=a.eval_seeds))
    save(done,dict(scores=scores,collected=collector.rows))
    del tree,mixed,total;gc.collect();torch.cuda.empty_cache()
    return collector


@torch.no_grad()
def supplement_search(net,collector,training,a,d,t,out,round_id):
    """Additional independent search roots avoid relying solely on reached games."""
    for last,actor in GROUPS:
        collector.new_source()
        x,y=broad_ranges(a.collect_roots,17000+round_id*101+last*3+actor,training,last,actor)
        tree=Tree(d,t,last,actor,depth=None if 17-last<=a.exact_tail else 2)
        tree.solve(x.cuda(),y.cuda(),updates=a.search_updates,model=net if len(tree.boundary) else None,
                   observer=lambda it,p,r:collector.observe(tree,r,it),observe_every=max(1,a.search_updates//4),
                   compute_values=False,evaluate_result=False)
    record(out,'collection_complete',round=round_id,raw_states=sum(sum(len(x) for x,y in parts) for parts in collector.rows.values()))


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(a.seed);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    if (out/'config.json').exists():
        old=json.loads((out/'config.json').read_text())
        if old!=vars(a):raise RuntimeError('Resume configuration differs; use a new output directory')
    else:write(out/'config.json',vars(a))
    record(out,'starting',config=vars(a),terminal_backend=os.environ.get('PBS_TERMINAL_BACKEND','reference'));d,t,c=game18('cuda')
    ref=torch.load(a.reference,map_location='cpu',weights_only=True)['train']
    for split,n in (('validation',a.validation_per_group),('initial',a.train_per_group)):
        requests={g:broad_ranges(n,a.seed+(100000 if split=='validation' else 0)+3*g[0]+g[1],
                                None if split=='validation' else ref,*g) for g in GROUPS}
        rows=label_groups(requests,out/split,a,out,d,t);save(out/f'{split}.pt',rows)
        if split=='validation':validation=rows
        else:training=rows
    net=ValueNet(d,t,c,width=a.width,residual=True).cuda()
    for round_id in range(a.rounds+1):
        if round_id:
            # Restores the previous model on resume before adding newly labelled states.
            previous=torch.load(out/f'round{round_id-1:02d}'/'model.pt',map_location='cuda',weights_only=True)
            net.load_state_dict(previous['model']);net.eval()
            collector=evaluate_and_collect(net,a,out,round_id-1,d,t)
            requests_path=out/f'requests{round_id:02d}.pt'
            if requests_path.exists():requests=torch.load(requests_path,weights_only=False)
            else:
                supplement_search(net,collector,training,a,d,t,out,round_id)
                requests,coverage=collector.requests(a.add_per_group,a.seed+round_id*100003,training)
                save(requests_path,requests);write(requests_path.with_suffix('.json'),coverage)
            additions=label_groups(requests,out/f'labels{round_id:02d}',a,out,d,t)
            # Measure new search-distribution error before training on those labels.
            record(out,'fresh_distribution_error',round=round_id,metrics=metrics(net,additions))
            training=cat([training,additions]);save(out/f'training{round_id:02d}.pt',training)
        fit(net,training,validation,a,out,round_id)
        evaluate_and_collect(net,a,out,round_id,d,t)
    record(out,'complete',rounds=a.rounds,training_states=len(training['x']),validation_states=len(validation['x']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--reference',default='artifacts/pbs18_20261103/main/dataset.pt')
    p.add_argument('--seed',type=int,default=9143);p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--train-per-group',type=int,default=512);p.add_argument('--validation-per-group',type=int,default=64)
    p.add_argument('--add-per-group',type=int,default=512);p.add_argument('--collect-roots',type=int,default=128)
    p.add_argument('--teacher-updates',type=int,default=256);p.add_argument('--teacher-max',type=int,default=16384)
    p.add_argument('--teacher-tolerance',type=float,default=.02)
    p.add_argument('--teacher-node-budget',type=int,default=16777216)
    p.add_argument('--width',type=int,default=256);p.add_argument('--fit-updates',type=int,default=12000)
    p.add_argument('--refit-updates',type=int,default=8000);p.add_argument('--fit-batch',type=int,default=1024)
    p.add_argument('--lr',type=float,default=.0003);p.add_argument('--search-updates',type=int,default=64)
    p.add_argument('--eval-seeds',type=int,default=16);p.add_argument('--exact-tail',type=int,default=4)
    a=p.parse_args()
    try:main(a)
    except Exception:
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True);record(out,'failed',error=traceback.format_exc());raise
