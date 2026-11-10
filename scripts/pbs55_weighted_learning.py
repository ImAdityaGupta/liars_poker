"""Belief-weighted PBS fitting. No reference opponent or hybrid policy is used."""
import copy, math, time
import torch
import torch.nn.functional as F
from scripts.pbs18_block_learning import split_mask
from scripts.pbs18_value_v2 import valid_range


def normalise(x):
    return x/x.sum(-1,keepdim=True).clamp_min(1e-30)


def hand_weights(deal,x,y,floor=.1):
    """Posterior plus a counterfactual coverage floor, in global seat order.

    deal already contains chance multiplicities and blockers. The floor removes
    own action reach, preserving values needed for deviations into this PBS.
    """
    x,y=valid_range(x),valid_range(y)
    masses=(y@deal.T,x@deal)
    return tuple((1-floor)*normalise(own*mass)+floor*normalise(mass)
                 for own,mass in zip((x,y),masses))


def fit_weighted(net,optimizer,replay,steps=3000,batch=1024,lr=1e-4,log=None,
                 floor=.1,loss_kind='huber',check_every=100,sampling_weights=None,
                 validation_mask=None,diagnostics=False,fresh_mask=None):
    log=log or (lambda **kw:None);started=time.perf_counter()
    data={k:torch.cat([r[k] for r in replay]) for k in replay[0]}
    validation=split_mask(data) if validation_mask is None else validation_mask.cpu().bool()
    device=net.deal.device
    assert len(validation)==len(data['last'])
    if not bool(validation.any()):raise RuntimeError('No held-out PBS groups')
    z={k:v.to(device) for k,v in data.items()};parts=[];weight_parts=[]
    with torch.no_grad():
        for begin in range(0,len(z['last']),2048):
            sl=slice(begin,begin+2048)
            parts.append(tuple(a.detach() for a in net.features(z['last'][sl],z['x'][sl],z['y'][sl],z['actor'][sl])))
            weight_parts.append(hand_weights(net.deal,z['x'][sl],z['y'][sl],floor))
        features=tuple(torch.cat([p[s] for p in parts]) for s in range(4))
        weights=tuple(torch.cat([p[s] for p in weight_parts]) for s in range(2))
    del parts,weight_parts
    train=(~validation).nonzero().flatten().to(device);val=validation.nonzero().flatten().to(device)
    fresh_start=len(z['last'])-len(replay[-1]['last'])
    if fresh_mask is not None:
        fresh_mask=fresh_mask.to(device).bool()
        assert len(fresh_mask)==len(z['last'])
    def row_weights(ids):
        w=z['count'][ids].float().clone();fresh=ids>=fresh_start
        groups=[fresh,~fresh] if len(replay)>1 else [torch.ones_like(fresh)]
        for group in groups:
            opening=group&(z['last'][ids]<0);other=group&~opening
            if bool(opening.any()) and bool(other.any()):
                w[opening]*=.05/w[opening].sum();w[other]*=.95/w[other].sum()
            elif bool(group.any()):w[group]/=w[group].sum()
        return w/w.sum()
    train_w,val_w=row_weights(train),row_weights(val)
    if sampling_weights is not None:
        supplied=sampling_weights.to(device)
        assert len(supplied)==len(z['last']) and bool(torch.isfinite(supplied).all()) and bool((supplied>=0).all())
        train_w=supplied[train];train_w=train_w/train_w.sum()
        val_w=supplied[val];val_w=val_w/val_w.sum()
    # Stable, evenly spaced subsets; no additional random draws or training changes.
    diagnostic_ids=train[torch.linspace(0,len(train)-1,min(4096,len(train)),device=device).long()]
    @torch.no_grad()
    def diagnostic_score(ids):
        totals=[[],[]];unweighted=[[],[]]
        for ix in ids.split(2048):
            pred=net.from_features(*(v[ix] for v in features))
            for s in (0,1):
                squared=(pred[s]-z[f'v{s}'][ix]).square()
                totals[s].append((squared*weights[s][ix]).sum(1))
                unweighted[s].append(squared.mean(1))
        return dict(seat_rmse=[float(torch.cat(v).mean().sqrt()) for v in totals],
                    uniform_seat_rmse=[float(torch.cat(v).mean().sqrt()) for v in unweighted],rows=len(ids))
    @torch.no_grad()
    def validate():
        errors=[];uniform=[];maxima=[]
        for ix in val.split(2048):
            pred=net.from_features(*(v[ix] for v in features))
            errors.append(sum(((pred[s]-z[f'v{s}'][ix]).square()*weights[s][ix]).sum(1) for s in (0,1))/2)
            uniform.append(sum((pred[s]-z[f'v{s}'][ix]).square().mean(1) for s in (0,1))/2)
            maxima.append(max(float(p.abs().max()) for p in pred))
        e=torch.cat(errors);u=torch.cat(uniform)
        result={'all':float((e*val_w).sum().sqrt()),'uniform':float(u.mean().sqrt()),'max_abs_value':max(maxima)}
        for label,mask in [('early',z['last'][val]<23),('middle',(z['last'][val]>=23)&(z['last'][val]<46)),('late',z['last'][val]>=46),('fresh',fresh_mask[val] if fresh_mask is not None else val>=fresh_start)]:
            result[label]=float((e[mask]*val_w[mask]).sum().div(val_w[mask].sum()).sqrt()) if bool(mask.any()) else None
        return result
    initial=validate();best=dict(initial);best_step=0
    train_before=diagnostic_score(diagnostic_ids) if diagnostics else None
    best_model=copy.deepcopy(net.state_dict());best_opt=copy.deepcopy(optimizer.state_dict())
    log(kind='fit_start',rows=len(train),validation_rows=len(val),rmse=initial,loss=loss_kind,floor=floor,lr=lr)
    sampled=train[torch.multinomial(train_w,steps*batch,replacement=True)].reshape(steps,batch)
    net.train();last_loss=None
    for step,ix in enumerate(sampled,1):
        # Persistent Adam; mild within-round decay, not a repeated cold restart.
        rate=lr*(.5+.5*(1+math.cos(math.pi*step/steps))/2)
        for group in optimizer.param_groups:group['lr']=rate
        pred=net.from_features(*(v[ix] for v in features));loss=0.
        for s in (0,1):
            err=(pred[s]-z[f'v{s}'][ix]).square() if loss_kind=='mse' else F.smooth_l1_loss(pred[s],z[f'v{s}'][ix],beta=.1,reduction='none')
            loss=loss+(err*weights[s][ix]).sum(1).mean()/2
        if not bool(torch.isfinite(loss)):raise RuntimeError('Nonfinite fitting loss')
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5);optimizer.step()
        last_loss=float(loss.detach()) if step%check_every==0 or step==steps else last_loss
        if step%check_every==0 or step==steps:
            score=validate()
            if score['all']<best['all']:
                best=score;best_step=step;best_model=copy.deepcopy(net.state_dict());best_opt=copy.deepcopy(optimizer.state_dict())
            log(kind='fit_progress',step=step,total=steps,rmse=score,best_step=best_step,training_loss=last_loss,seconds=time.perf_counter()-started)
            if step>=1000 and step-best_step>=800:
                log(kind='fit_early_stop',step=step,best_step=best_step,reason='800 updates without held-out improvement')
                break
    net.load_state_dict(best_model);optimizer.load_state_dict(best_opt);net.eval()
    extra=dict(train_before=train_before,train_after=diagnostic_score(diagnostic_ids),
               validation_by_seat=diagnostic_score(val)) if diagnostics else {}
    return dict(seconds=time.perf_counter()-started,selected_step=best_step,initial_rmse=initial,rmse=best,
        rows=len(train),validation_rows=len(val),loss_kind=loss_kind,lr=lr,floor=floor,
        relative_improvement=1-best['all']/max(initial['all'],1e-12),accepted=best_step>0,attempted_steps=step,**extra)
