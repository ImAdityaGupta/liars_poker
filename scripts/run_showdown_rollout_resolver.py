"""Benchmark and evaluate a single later rollout-based CFR+ intervention."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.showdown_four_meta_core import Game,load,write_json
from scripts.showdown_rollout_resolver import RolloutResolver,root_ranges,menu_values,solve_menu,worst_value
from liars_poker.eval.gpu_sampled_best_response import TensorD1Evaluator,counter_uniforms


@torch.no_grad()
def collect_roots(g,games=8192,depth=4):
    pairs=g.pairs[torch.multinomial(g.weights,games,replacement=True)]
    history=torch.zeros(games,g.k,device=g.device)
    for d in range(depth):
        actor=d%2;p=g.actual_probs(history,pairs[:,actor],actor)
        action=torch.multinomial(p,1).squeeze(1)
        keep=action>0;history=history[keep];pairs=pairs[keep];action=action[keep]
        if not len(history):break
        history[torch.arange(len(history),device=g.device),action-1]=1
    if not len(history):return [],0.
    unique,counts=torch.unique(history,dim=0,return_counts=True)
    rows=[dict(history=h.nonzero().flatten().tolist(),count=int(c)) for h,c in zip(unique,counts)]
    return sorted(rows,key=lambda z:-z['count']),len(history)/games


class ResolverEvaluator(TensorD1Evaluator):
    def __init__(self,g,resolver,deadline=float('inf')):
        super().__init__(g.policy,inference_rows=65536,parent_chunk=8)
        self.resolver=resolver;self.deadline=deadline;self.eligible=0
        self.resolver.deadline=deadline
    def probabilities(self,histories,actor):
        if time.monotonic()>self.deadline:raise TimeoutError('Evaluation budget exhausted')
        if actor==self.resolver.seat:self.eligible+=int((histories.sum(1)==self.resolver.depth).sum())
        return self.resolver.probabilities(histories,actor)

    @torch.inference_mode()
    def play_draws(self,hands,uniforms,seat):
        # Same exact opponent-hand marginalization as TensorD1Evaluator, with
        # an explicit record of ACTUAL reached decisions (not search queries).
        hands=torch.as_tensor(hands,device=self.device,dtype=torch.long)
        uniforms=torch.as_tensor(uniforms,device=self.device,dtype=torch.float64)
        count=len(hands);h=torch.zeros(count,self.k,device=self.device)
        belief=self.blockers[seat][hands].clone();belief/=belief.sum(1,keepdim=True)
        active=torch.arange(count,device=self.device);scores=torch.empty(count,device=self.device,dtype=torch.float64)
        triggers=torch.zeros(count,device=self.device,dtype=torch.bool)
        for decision in range(self.k+1):
            if not len(active):break
            actor=decision%2
            if decision==self.resolver.depth:triggers[active]=True
            if actor==seat:action=self.choose_actions(h,hands,belief,seat,decision)
            else:
                unique,inv=torch.unique(h,dim=0,return_inverse=True)
                p=self.probabilities(unique,actor)[inv].double();p/=p.sum(-1,keepdim=True)
                mass=(belief[:,:,None]*p).sum(1);cdf=mass.cumsum(1)
                action=(cdf<=uniforms[active,decision,None]*cdf[:,-1:]).sum(1).clamp_max(self.k)
                belief*=p.gather(2,action[:,None,None].expand(-1,p.shape[1],1)).squeeze(2)
                belief/=belief.sum(1,keepdim=True)
            terminal=action==0
            if bool(terminal.any()):
                truth=self.truth[seat][hands[terminal]]
                truth=truth.gather(2,self.last(h[terminal])[:,None,None].expand(-1,truth.shape[1],1)).squeeze(2)
                scores[active[terminal]]=(belief[terminal]*(1-truth if actor==seat else truth)).sum(1)
            keep=~terminal;h,hands,belief,active=(v[keep] for v in (h,hands,belief,active))
            if len(active):h[torch.arange(len(active),device=self.device),action[keep]-1]=1
        if len(active):raise RuntimeError('Nonterminating evaluation')
        self.last_triggers=triggers.cpu().numpy()
        return scores.cpu().numpy()


def stats(v):
    mean=float(np.mean(v));ci=float(np.std(v,ddof=1)/np.sqrt(len(v))*1.96)
    return dict(mean=mean,low=mean-ci,high=mean+ci,n=len(v))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1);torch.manual_seed(2026110204);torch.set_float32_matmul_precision('high')
    a.output.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    def log(**row):
        row.update(time=time.time(),elapsed=time.monotonic()-start)
        write_json(a.output/'progress.json',row)
        with (a.output/'trace.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    g=Game(load(a.baseline));log(stage='loaded',baseline=str(a.baseline))
    config=dict(baseline=str(a.baseline.resolve()),seat=a.seat,reps=a.reps,updates=a.updates,
                first_only=a.first_only,trajectory_batch=a.batch,seed=20261102)
    manifest=a.output/'policy_config.json'
    if manifest.exists():assert json.loads(manifest.read_text())==config,'Use a new output for a changed policy'
    else:write_json(manifest,config)
    resolver=RolloutResolver(g,seat=a.seat,reps=a.reps,updates=a.updates,mix=.25,
        trajectory_batch=a.batch,directory=a.output/'roots',first_only=a.first_only,log=log)
    roster,reach=collect_roots(g,depth=resolver.depth)
    write_json(a.output/'root_discovery.json',dict(games=8192,reached=reach,roots=roster))
    log(stage='root_discovery',reach=reach,unique=len(roster))
    if not roster:raise RuntimeError('No reached intervention roots')
    selected=roster[:1] if a.benchmark_roots else []
    if a.benchmark_roots>1:
        early=min(roster[:min(32,len(roster))],key=lambda z:z['history'][-1])
        if early!=selected[0]:selected.append(early)
        selected.extend(z for z in roster if z not in selected and len(selected)<a.benchmark_roots)
    benchmark=[]
    for row in selected:
        key=tuple(row['history']);h=torch.zeros(1,g.k,device=g.device);h[:,list(key)]=1
        joint,_=root_ranges(g,h[0]);joint=joint if a.seat==0 else joint.T
        ref=g.probabilities(h,a.seat)[0].float()
        log(stage='benchmark_values',history=list(key),reps=a.reps)
        began=time.perf_counter()
        train,cols=menu_values(g,resolver.oracle,key,a.reps,resolver.seed,trajectory_batch=a.batch,first_only=a.first_only)
        value_seconds=time.perf_counter()-began
        log(stage='benchmark_values_complete',history=list(key),seconds=value_seconds,oracle_stats=resolver.oracle.stats)
        t=time.perf_counter();p,snapshots=solve_menu(train,joint,ref[:,cols],a.updates,checkpoints=(20,100,a.updates))
        solve_seconds=time.perf_counter()-t
        # Save the same deterministic solution that future on-demand queries use.
        full=torch.zeros_like(ref);full[:,cols]=p
        torch.save(dict(config=resolver.config(),solved=full.cpu()),resolver.directory/('_'.join(map(str,key))+'.pt'))
        if a.heldout_reps:
            log(stage='heldout_values',history=list(key),reps=a.heldout_reps)
            t=time.perf_counter()
            held,_=menu_values(g,resolver.oracle,key,a.heldout_reps,resolver.seed,stream=1,trajectory_batch=a.batch,first_only=a.first_only)
            held_seconds=time.perf_counter()-t
        else:held=None;held_seconds=0.
        scores=[]
        for iteration,pi in sorted(snapshots.items()):
            for mix in (.25,1.):
                candidate=(1-mix)*ref[:,cols]+mix*pi
                z=dict(updates=iteration,mix=mix,train_gain=float(worst_value(train,joint,candidate)-worst_value(train,joint,ref[:,cols]))/2)
                if held is not None:z['heldout_gain']=float(worst_value(held,joint,candidate)-worst_value(held,joint,ref[:,cols]))/2
                scores.append(z)
        record=dict(history=list(key),value_seconds=value_seconds,solve_seconds=solve_seconds,heldout_seconds=held_seconds,scores=scores)
        benchmark.append(record);write_json(a.output/'benchmark.json',benchmark);log(stage='benchmark_complete',**record)
        torch.save(dict(train=train.cpu(),heldout=None if held is None else held.cpu(),cols=cols.cpu(),joint=joint.cpu(),reference=ref[:,cols].cpu()),a.output/('benchmark_'+'_'.join(map(str,key))+'.pt'))
    if a.benchmark_only:
        log(stage='benchmark_only_complete');return
    check=RolloutResolver(g,seat=a.seat,mix=0)
    reference_eval=ResolverEvaluator(g,check)
    draws=counter_uniforms(2026110211,0,32,g.k+2,1-a.seat)
    hands=np.searchsorted(g.hand_cdf[1-a.seat].cpu().numpy(),draws[:,0])
    actual=reference_eval.play_draws(hands,draws[:,1:],1-a.seat)
    expected=g.play_draws(hands,draws[:,1:],1-a.seat)
    np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-7)
    log(stage='zero_mix_evaluator_check',max_difference=float(np.max(np.abs(actual-expected))))
    scores={};attacker=1-a.seat;deadline=time.monotonic()+a.eval_seconds
    base_scores=[];variants={mix:[] for mix in a.mixes};triggers={mix:[] for mix in a.mixes}
    # Shared deterministic root solutions for all mixtures, not shared attackers.
    evaluators={}
    for mix in a.mixes:
        rr=RolloutResolver(g,seat=a.seat,reps=a.reps,updates=a.updates,mix=mix,
             trajectory_batch=a.batch,directory=a.output/'roots',first_only=a.first_only,log=log)
        rr.oracle=resolver.oracle
        evaluators[mix]=ResolverEvaluator(g,rr,deadline=deadline)
    for begin in range(0,a.games,a.eval_batch):
        count=min(a.eval_batch,a.games-begin)
        draws=counter_uniforms(2026110211,begin,count,g.k+2,attacker)
        hands=np.searchsorted(g.hand_cdf[attacker].cpu().numpy(),draws[:,0])
        base=1-g.play_draws(hands,draws[:,1:],attacker);base_scores.extend(base)
        try:
            for mix,evaluator in evaluators.items():
                log(stage='fresh_d1_batch',mix=mix,begin=begin,count=count)
                v=1-evaluator.play_draws(hands,draws[:,1:],attacker);variants[mix].extend(v)
                triggers[mix].extend(evaluator.last_triggers)
                raw=np.asarray(variants[mix]);reference=np.asarray(base_scores[:len(raw)])
                scores[str(mix)]=dict(win=stats(raw),baseline=stats(reference),paired_gain=stats(raw-reference),
                    roots=evaluator.resolver.stats,eligible_queries=evaluator.eligible)
                scores[str(mix)]['actual_intervention_fraction']=float(np.mean(triggers[mix]))
                np.savez(a.output/f'scores_mix{mix}.npz',candidate=raw,baseline=reference)
                write_json(a.output/'scores.json',scores);log(stage='fresh_d1_score',mix=mix,**scores[str(mix)])
        except TimeoutError:
            log(stage='evaluation_budget',completed={str(m):len(v) for m,v in variants.items()});break
    write_json(a.output/'summary.json',dict(baseline=str(a.baseline),seat=a.seat,depth=resolver.depth,
        menu=['hybrid','first_D1_then_hybrid' if a.first_only else 'full_frozen_D1','always_call'],
        reps=a.reps,updates=a.updates,reach_selfplay=reach,benchmark=benchmark,scores=scores,
        seconds=time.monotonic()-start,safety='unsafe posterior-root menu game; mixtures are not a guarantee'))
    log(stage='complete',scores=scores)


if __name__=='__main__':
    import fcntl
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--baseline',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seat',type=int,default=0)
    p.add_argument('--reps',type=int,default=2);p.add_argument('--heldout-reps',type=int,default=4)
    p.add_argument('--updates',type=int,default=100);p.add_argument('--batch',type=int,default=131072)
    p.add_argument('--benchmark-roots',type=int,default=2);p.add_argument('--benchmark-only',action='store_true')
    p.add_argument('--first-only',action='store_true');p.add_argument('--games',type=int,default=64)
    p.add_argument('--eval-batch',type=int,default=8);p.add_argument('--eval-seconds',type=float,default=300)
    p.add_argument('--mixes',type=float,nargs='+',default=[.25,1.]);a=p.parse_args()
    a.baseline=a.baseline or a.root/'baseline'
    with (a.root/'rotation_owner.lock').open('a') as l1,(a.root/'owner.lock').open('a') as l2,(a.root.parent/'showdown_rank6_rotation_20261028/owner.lock').open('a') as l3:
        for lock in (l1,l2,l3):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)
