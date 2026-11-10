"""Batched PBS collection and persistent-Adam fitting."""
import copy,math,time
import torch
import torch.nn.functional as F
from scripts.pbs18_block_learning import draw_iterations,row,split_mask
from scripts.pbs30_sampling import advance_block


@torch.no_grad()
def collect(search,episodes,updates,log,query_sink=None):
    start=time.perf_counter();d=search.d;root=d.new_full((1,len(d)),1/len(d));tree=search.tree(-1,0)
    solved=search.solve(-1,0,root,root,updates,trace=True)
    records=[row(tree,root,root,solved['values'],episodes)];children=[];fallbacks=0;impossible=0
    draws=draw_iterations(episodes,updates,d.device)-1
    # Avoid expanding all episode policies simultaneously (over 1 GiB at 30 claims).
    for begin in range(0,episodes,512):
        ids=draws[begin:begin+512];n=len(ids)
        if query_sink is not None:query_sink(tree,solved['trace'][ids],root.expand(n,-1),root.expand(n,-1))
        child=advance_block(tree,solved['trace'][ids],root.expand(n,-1),root.expand(n,-1),.25)
        fallbacks+=child['fallbacks']
        impossible+=child['impossible_joint']
        if len(child['last']):children.append(child)
    del solved
    def join(parts):return {k:torch.cat([p[k] for p in parts]) for k in ('last','actor','x','y')} if parts else {'last':[]}
    pending=join(children);stage=1;states=1
    log(kind='collection_stage',stage=0,active=len(pending['last']),targets=states,seconds=time.perf_counter()-start)
    while len(pending['last']):
        children=[]
        groups=sorted(set(zip(pending['last'].tolist(),pending['actor'].tolist())))
        for last,actor in groups:
            ix=((pending['last']==last)&(pending['actor']==actor)).nonzero().flatten()
            tree=search.tree(last,actor);chunk=search.batch(last,actor);started=time.perf_counter()
            for begin in range(0,len(ix),chunk):
                ids=ix[begin:begin+chunk];x=pending['x'][ids];y=pending['y'][ids]
                result=search.solve(last,actor,x,y,updates,draw_iterations(len(ids),updates,d.device))
                if not all(bool(torch.isfinite(v).all()) for v in result['values']):raise RuntimeError('Nonfinite targets')
                records.append(row(tree,x,y,result['values']));states+=len(ids)
                if query_sink is not None:query_sink(tree,result['sampled_policy'],x,y)
                child=advance_block(tree,result['sampled_policy'],x,y,.25);fallbacks+=child['fallbacks'];impossible+=child['impossible_joint']
                if len(child['last']):children.append(child)
            log(kind='collection_group',stage=stage,last=last,actor=actor,roots=len(ix),batch=chunk,
                seconds=time.perf_counter()-started,targets=states,impossible_joint=impossible)
        pending=join(children);stage+=1
        if stage>search.t.shape[-1]//2+2:raise RuntimeError('Trajectory exceeded game length')
    data={k:torch.cat([r[k] for r in records]) for k in records[0]}
    return data,dict(seconds=time.perf_counter()-start,targets=states,episodes=episodes,fallbacks=fallbacks,
                     impossible_joint=impossible,
                     duplicate_belief_rows_reused=search.deduplicated_rows,
                     by_last={str(int(k)):int((data['last']==k).sum()) for k in data['last'].unique()})


def fit(net,optimizer,replay,steps,batch,lr,log,constant_lr=False,checkpoint_callback=None):
    started=time.perf_counter();data={k:torch.cat([r[k] for r in replay]) for k in replay[0]}
    valid=split_mask(data);train=~valid;device=net.deal.device
    if not bool(valid.any()):raise RuntimeError('No validation PBSs')
    z={k:v.to(device) for k,v in data.items()};parts=[]
    with torch.no_grad():
        for begin in range(0,len(z['last']),4096):
            sl=slice(begin,begin+4096);parts.append(tuple(v.detach() for v in net.features(z['last'][sl],z['x'][sl],z['y'][sl],z['actor'][sl])))
        features=tuple(torch.cat([p[s] for p in parts]) for s in range(4))
    del parts
    ids=train.nonzero().flatten().to(device);val=valid.nonzero().flatten().to(device)
    fresh_start=len(data['last'])-len(replay[-1]['last']);fresh=ids>=fresh_start
    weights=z['count'][ids].clone()
    groups=[fresh,~fresh] if len(replay)>1 else [torch.ones_like(fresh)]
    for group in groups:
        opening=group&(z['last'][ids]<0);other=group&~opening
        if bool(opening.any()) and bool(other.any()):
            weights[opening]*=.05/weights[opening].sum();weights[other]*=.95/weights[other].sum()
        elif bool(group.any()):weights[group]/=weights[group].sum()
    weights/=weights.sum()
    @torch.no_grad()
    def validate():
        sums={};counts={}
        for ix in val.split(2048):
            pred=net.from_features(*(v[ix] for v in features))
            err=sum((pred[s]-z[f'v{s}'][ix]).square().mean(1) for s in (0,1))/2
            for label,mask in [('all',torch.ones_like(ix,dtype=torch.bool)),('early',z['last'][ix]<10),
                               ('middle',(z['last'][ix]>=10)&(z['last'][ix]<20)),('late',z['last'][ix]>=20)]:
                sums[label]=sums.get(label,0.)+float(err[mask].sum());counts[label]=counts.get(label,0)+int(mask.sum())
        return {k:math.sqrt(sums[k]/max(1,counts[k])) for k in sums}
    # Match model AND Adam moments when selecting a validation checkpoint.
    best=validate();best_step=0;best_model=copy.deepcopy(net.state_dict());best_opt=copy.deepcopy(optimizer.state_dict())
    log(kind='fit_start',rows=len(ids),validation_rows=len(val),rmse=best)
    sampled=ids[torch.multinomial(weights,steps*batch,replacement=True)].reshape(steps,batch)
    net.train()
    for step,ix in enumerate(sampled,1):
        for group in optimizer.param_groups:group['lr']=lr if constant_lr else lr*(.2+.8*(1+math.cos(math.pi*step/steps))/2)
        pred=net.from_features(*(v[ix] for v in features))
        loss=sum(F.smooth_l1_loss(pred[s],z[f'v{s}'][ix],beta=.1) for s in (0,1))/2
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);optimizer.step()
        if step%500==0 or step==steps:
            score=validate()
            if score['all']<best['all']:
                best=score;best_step=step;best_model=copy.deepcopy(net.state_dict());best_opt=copy.deepcopy(optimizer.state_dict())
            log(kind='fit_progress',step=step,total=steps,rmse=score,best_step=best_step,seconds=time.perf_counter()-started)
            if checkpoint_callback is not None:checkpoint_callback(step,score)
    net.load_state_dict(best_model);optimizer.load_state_dict(best_opt);net.eval()
    return dict(seconds=time.perf_counter()-started,selected_step=best_step,rmse=best,
                optimizer_step=max((float(s['step']) for s in optimizer.state.values()),default=0),rows=len(ids))
