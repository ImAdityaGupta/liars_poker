"""Bounded VM pilot: rollout initialization, search/value training, fresh D1.

No production policy is overwritten. Values and playable search settings are
saved together. Average-policy range handoff is unsafe; this is not a claim of
ReBeL's theoretical guarantees. D1 always queries the actual search target.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.showdown_four_meta_core import Game,load,write_json
from scripts.showdown_belief_search import BeliefValue,SearchPolicy,search,normalize
from liars_poker.eval.gpu_sampled_best_response import TensorD1Evaluator,counter_uniforms


@torch.no_grad()
def sample_positions(g,count=256,provider=None):
    """Actual games, 10% uniform legal exploration with matching reach updates."""
    pair=g.pairs[torch.multinomial(g.weights,count,replacement=True)]
    h=torch.zeros(count,g.k,device=g.device)
    r=[torch.ones(count,len(x),device=g.device) for x in g.hands]
    rows=[]
    for depth in range(g.k+1):
        if not len(h):break
        actor=depth%2
        for j in range(len(h)):rows.append((h[j].clone(),normalize(r[0][j]),normalize(r[1][j]),actor))
        pi=(g if provider is None else provider).probabilities(h,actor).float()
        legal=g.legal[g.last(h)+1].float()
        pi=.9*pi+.1*normalize(legal)[:,None]
        action=torch.multinomial(pi[torch.arange(len(h),device=g.device),pair[:,actor]],1).squeeze(1)
        r[actor]*=pi.gather(2,action[:,None,None].expand(-1,pi.shape[1],1)).squeeze(2)
        keep=action>0;h=h[keep];pair=pair[keep];r=[x[keep] for x in r];action=action[keep]
        if len(h):h[torch.arange(len(h),device=g.device),action-1]=1
    return rows


@torch.no_grad()
def rollout_labels(g,rows,replicates=2,root_batch=4):
    """Every compatible deal per root; batched sampled frozen continuations."""
    labels=[];pairs=g.pairs;npair=len(pairs)
    deal=torch.zeros(len(g.hands[0]),len(g.hands[1]),device=g.device)
    deal[pairs[:,0],pairs[:,1]]=g.weights.float()
    for begin in range(0,len(rows),root_batch):
        part=rows[begin:begin+root_batch];h=torch.stack([z[0] for z in part])
        outcomes=torch.zeros(len(part),npair,device=g.device)
        for rep in range(replicates):
            hh=h[:,None].expand(-1,npair,-1).reshape(-1,g.k).clone()
            pp=pairs.repeat(len(part),1);ids=torch.arange(len(hh),device=g.device)
            scores=torch.empty(len(hh),device=g.device)
            for step in range(g.k+1):
                if not len(ids):break
                actors=hh.sum(1).long()%2;act=torch.zeros(len(hh),device=g.device,dtype=torch.long)
                for actor in (0,1):
                    mask=actors==actor
                    if bool(mask.any()):
                        pr=g.actual_probs(hh[mask],pp[mask,actor],actor)
                        act[mask]=torch.multinomial(pr,1).squeeze(1)
                call=act==0
                for actor in (0,1):
                    mask=call&(actors==actor)
                    if bool(mask.any()):scores[ids[mask]]=g.terminal(g.last(hh[mask]),pp[mask],actor).float()
                keep=~call;hh=hh[keep];pp=pp[keep];ids=ids[keep];act=act[keep]
                if len(ids):hh[torch.arange(len(ids),device=g.device),act-1]=1
            assert not len(ids)
            outcomes+=scores.reshape(len(part),npair)/replicates
        matrices=torch.zeros(len(part),*deal.shape,device=g.device)
        matrices[:,pairs[:,0],pairs[:,1]]=outcomes
        x=torch.stack([z[1] for z in part]);y=torch.stack([z[2] for z in part])
        v0=(matrices*deal[None]*y[:,None]).sum(2)/(y@deal.T).clamp_min(1e-30)
        v1=-(matrices*deal[None]*x[:,:,None]).sum(1)/(x@deal).clamp_min(1e-30)
        labels.extend([(a.clone(),b.clone()) for a,b in zip(v0,v1)])
    return labels


def fit(model,optimizer,rows,labels,steps=200):
    # The sampled ROOT determines its weight; all private hands get supervision.
    h=torch.stack([z[0] for z in rows]);x=torch.stack([z[1] for z in rows]);y=torch.stack([z[2] for z in rows])
    actors=torch.tensor([z[3] for z in rows],device=h.device)
    target=[torch.stack([z[j] for z in labels]).detach().clone() for j in (0,1)]
    losses=[]
    for _ in range(steps):
        ids=torch.randint(len(rows),(min(128,len(rows)),),device=h.device)
        optimizer.zero_grad(set_to_none=True);loss=0.
        for actor in (0,1):
            ix=ids[actors[ids]==actor]
            if len(ix):
                v=model(h[ix],x[ix],y[ix],actor)
                loss+=sum((v[j]-target[j][ix]).square().mean() for j in (0,1))*len(ix)/len(ids)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step();losses.append(float(loss.detach()))
    return float(np.mean(losses[-20:]))


class SearchEvaluator(TensorD1Evaluator):
    def __init__(self,g,provider,timeout):
        super().__init__(g.policy,inference_rows=65536,parent_chunk=8)
        self.provider=provider;self.deadline=time.monotonic()+timeout
    def probabilities(self,histories,actor):
        if time.monotonic()>self.deadline:raise TimeoutError('Fresh search-policy D1 evaluation time budget')
        return self.provider.probabilities(histories,actor)


def evaluate(g,model,updates,games,log,seconds=240):
    provider=SearchPolicy(g,model,updates=updates,batch=4)
    evaluator=SearchEvaluator(g,provider,seconds);scores={}
    for seat in (0,1):
        # Seat is the attacker. Report the OTHER seat's defender win rate.
        draws=counter_uniforms(2026110209,0,games,g.k+2,seat)
        hands=np.searchsorted(g.hand_cdf[seat].cpu().numpy(),draws[:,0])
        start=time.perf_counter()
        try:
            with torch.no_grad():out=evaluator.play_draws(hands,draws[:,1:],seat)
            z=1-np.asarray(out);mean=float(z.mean());ci=float(1.96*z.std(ddof=1)/np.sqrt(len(z)))
            scores[str(1-seat)]=dict(win=mean,low=mean-ci,high=mean+ci,games=games,seconds=time.perf_counter()-start)
            log(stage='fresh_d1',defender=1-seat,**scores[str(1-seat)],searched_roots=provider.solved)
        except TimeoutError as e:
            scores[str(1-seat)]=dict(incomplete=str(e),searched_roots=provider.solved,seconds=time.perf_counter()-start)
            log(stage='fresh_d1_budget',defender=1-seat,**scores[str(1-seat)])
            break
    return scores


def run(a):
    torch.set_num_threads(1);torch.manual_seed(20261102);np.random.seed(20261102)
    torch.set_float32_matmul_precision('high')
    a.output.mkdir(parents=True,exist_ok=True);began=time.time()
    def log(**row):
        row.update(time=time.time(),elapsed=time.time()-began)
        write_json(a.output/'progress.json',row)
        with (a.output/'trace.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    log(stage='loading',baseline=str(a.baseline))
    g=Game(load(a.baseline));deal=torch.zeros(len(g.hands[0]),len(g.hands[1]),device=g.device)
    deal[g.pairs[:,0],g.pairs[:,1]]=g.weights.float()
    model=BeliefValue(deal,g.truth[0].float(),zero_sum=a.zero_sum).to(g.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    start=time.perf_counter();rows=sample_positions(g,128)
    order=torch.randperm(len(rows)).tolist();rows=[rows[j] for j in order[:a.roots]]
    # Include opening and broad earlier histories, not only trivial late roots.
    log(stage='bootstrap_rollouts',roots=len(rows),pairs=len(g.pairs),replicates=a.replicates)
    labels=[]
    for begin in range(0,len(rows),16):
        labels.extend(rollout_labels(g,rows[begin:begin+16],a.replicates))
        log(stage='bootstrap_rollouts',done=len(labels),total=len(rows),seconds=time.perf_counter()-start)
    bootstrap_seconds=time.perf_counter()-start
    loss=fit(model,optimizer,rows,labels,steps=600)
    log(stage='bootstrap_fit',loss=loss,seconds=time.perf_counter()-start)
    torch.save(dict(model=model.state_dict(),baseline=str(a.baseline),search_updates=a.updates,zero_sum=a.zero_sum),a.output/'bootstrap.pt')
    # Actual full-branching opening searches, sweep upwards until measured.
    timings=[]
    for size in (1,2,4,8,16):
        h=torch.zeros(size,g.k,device=g.device);x=torch.ones(size,deal.shape[0],device=g.device);y=torch.ones(size,deal.shape[1],device=g.device)
        torch.cuda.synchronize();t=time.perf_counter()
        search(deal,model.truth,h,normalize(x),normalize(y),0,model,updates=4)
        torch.cuda.synchronize();seconds=time.perf_counter()-t
        timings.append(dict(batch=size,seconds=seconds,roots_per_second=size/seconds))
        log(stage='search_batch_sweep',**timings[-1])
    best=max(timings,key=lambda z:z['roots_per_second'])['batch']
    # Five-minute search/value improvement budget; fixed iteration output names.
    train_start=time.perf_counter();rounds=[];replay_rows=list(rows);replay_labels=list(labels)
    while time.perf_counter()-train_start<a.seconds:
        round_id=len(rounds)+1;model.eval();groups=defaultdict(list)
        indices=np.random.choice(len(replay_rows),min(64,len(replay_rows)),replace=False)
        for ix in indices:
            z=replay_rows[ix];last=int(torch.where(z[0].bool(),g.indices,-1).max())
            groups[(z[3],last)].append(z)
        newrows=[];newlabels=[];t=time.perf_counter()
        for (actor,last),group in groups.items():
            for begin in range(0,len(group),best):
                part=group[begin:begin+best];h,x,y=[torch.stack([z[j] for z in part]) for j in range(3)]
                initial=g.probabilities(h,actor).float()
                _,vs=search(deal,model.truth,h,x,y,actor,model,updates=a.updates,initial=initial)
                newrows.extend(part);newlabels.extend([(v.clone(),w.clone()) for v,w in zip(*vs)])
        search_seconds=time.perf_counter()-t
        replay_rows.extend(newrows);replay_labels.extend(newlabels)
        model.train();loss=fit(model,optimizer,replay_rows,replay_labels,steps=100)
        record=dict(round=round_id,search_seconds=search_seconds,roots=len(newrows),loss=loss,
                    training_seconds=time.perf_counter()-train_start)
        rounds.append(record);log(stage='search_training',**record)
        torch.save(dict(model=model.state_dict(),baseline=str(a.baseline),search_updates=a.updates,round=round_id,zero_sum=a.zero_sum),a.output/'latest.pt')
        # Add positions reached by repeated search itself, every second round.
        if round_id%2==0 and time.perf_counter()-train_start<a.seconds:
            t=time.perf_counter();provider=SearchPolicy(g,model,updates=a.updates,batch=best)
            fresh=sample_positions(g,8,provider=provider)
            # New positions are solved next round; provisional labels from current net.
            for z in fresh:
                with torch.no_grad():v=model(z[0][None],z[1][None],z[2][None],z[3])
                replay_rows.append(z);replay_labels.append((v[0][0].clone(),v[1][0].clone()))
            log(stage='search_selfplay',new_positions=len(fresh),searched_roots=provider.solved,seconds=time.perf_counter()-t)
    training_seconds=time.perf_counter()-train_start
    model.eval();log(stage='evaluation',training_seconds=training_seconds)
    # Frozen base score is an evaluation reference, not a new training control.
    controls={}
    for seat in (0,1):
        draws=counter_uniforms(2026110209,0,a.games,g.k+2,seat)
        hands=np.searchsorted(g.hand_cdf[seat].cpu().numpy(),draws[:,0])
        z=1-g.play_draws(hands,draws[:,1:],seat)
        controls[str(1-seat)]=dict(win=float(z.mean()),games=len(z))
    scores=evaluate(g,model,a.updates,a.games,log,seconds=a.eval_seconds)
    summary=dict(bootstrap_seconds=bootstrap_seconds,rounds=rounds,timings=timings,baseline=controls,
                 fresh_d1=scores,safety='unsafe average-policy range handoff',baseline_path=str(a.baseline),
                 actual_training_seconds=training_seconds,total_seconds=time.time()-began)
    write_json(a.output/'summary.json',summary);log(stage='complete',scores=scores)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--baseline',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=300);p.add_argument('--roots',type=int,default=256)
    p.add_argument('--replicates',type=int,default=2);p.add_argument('--updates',type=int,default=16)
    p.add_argument('--games',type=int,default=64);p.add_argument('--eval-seconds',type=float,default=240)
    p.add_argument('--zero-sum',action='store_true')
    a=p.parse_args();a.baseline=a.baseline or a.root/'baseline'
    import fcntl
    with (a.root/'rotation_owner.lock').open('a') as l1,(a.root/'owner.lock').open('a') as l2,(a.root.parent/'showdown_rank6_rotation_20261028/owner.lock').open('a') as l3:
        for lock in (l1,l2,l3):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)
