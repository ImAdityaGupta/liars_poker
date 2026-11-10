"""Resumable two-seat four-claim meta loop, intended for hourly GPU visits."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import torch
import zstandard as zstd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.showdown_four_meta_core import (Game,D1Oracle,FourCFR,Columns,load,
    write_json,read_json,rollout,exact_call_values)
from liars_poker.eval.gpu_sampled_best_response import counter_uniforms
from scripts.showdown_meta_storage import solve_save_budget


def status(root,stage,**kw):
    old=read_json(root/'status.json') if stage=='yielded' else {}
    if stage=='yielded':old['resume_stage']=old.get('stage')
    old.update(stage=stage,updated_unix=time.time(),meta_started=True,**kw)
    write_json(root/'status.json',old)


def paused(root,deadline):return (root/'PAUSE').exists() or time.time()>=deadline


def column(root,name,target_policy,kind,target,config,deadline):
    directory=root/'columns'/name;directory.mkdir(parents=True,exist_ok=True)
    if read_json(directory/'manifest.json').get('complete'):return True
    if paused(root,deadline):return False
    g=Game(load(root/'baseline'));oracle=(D1Oracle(load(target_policy),1-target,
        public_batch=config.get('oracle_public_batch',1024),child_batch=config.get('oracle_child_batch',2048)) if kind=='d1' else None)
    block=config.get('column_block_size',1024);total=len(g.public);manifest=dict(shape=[total,len(g.pairs)],block_size=block,
        kind=kind,target=target,target_policy=str(target_policy),replicas=config['replicas'],
        order='colex',utility='P1 +/-1',complete=False)
    existing=read_json(directory/'manifest.json')
    for key in ('shape','block_size','kind','target','target_policy','replicas'):
        if existing and existing[key]!=manifest[key]:raise ValueError('Column provenance changed: '+key)
    write_json(directory/'manifest.json',manifest)
    completed=sum(min(block,total-int(p.stem)) for p in directory.glob('*.zst'))
    start=time.perf_counter();fresh=0
    for lo in range(0,total,block):
        path=directory/f'{lo:07d}.zst'
        if path.exists():continue
        if paused(root,deadline):break
        if shutil.disk_usage(root).free<8*2**30:
            status(root,'disk_space_required',column=name);return False
        hi=min(total,lo+block);values=np.empty((hi-lo,len(g.pairs)),np.float16)
        root_batch=config['d1_root_batch'] if kind=='d1' else config['root_batch']
        for begin in range(lo,hi,root_batch):
            end=min(hi,begin+root_batch)
            status(root,'continuation',column=name,target=target,completed_histories=completed+begin-lo,
                   total_histories=total,history_batch=root_batch,replicas=config['replicas'])
            if kind=='call':v=exact_call_values(g,g.public[begin:end],target)
            else:
                tb=config['trajectory_batch']
                while True:
                    try:
                        v=rollout(g,g.public[begin:end],replicas=config['replicas'],oracle=oracle,
                                  seed=config['seed']+begin,trajectory_batch=tb)
                        break
                    except torch.OutOfMemoryError:
                        if tb<=131072:raise
                        tb//=2;torch.cuda.empty_cache()
                        print(json.dumps(dict(event='bounded_trajectory_retry',column=name,begin=begin,batch=tb)),flush=True)
            if not np.isfinite(v).all() or abs(v).max()>1.00001:raise FloatingPointError('Invalid leaf values')
            values[begin-lo:end-lo]=v
        tmp=path.with_suffix('.tmp');tmp.write_bytes(zstd.ZstdCompressor(level=3,write_checksum=True).compress(values.tobytes()));tmp.replace(path)
        completed+=hi-lo;fresh+=hi-lo;seconds=time.perf_counter()-start
        row=dict(column=name,completed_histories=completed,total_histories=total,
                 active_seconds=seconds,fresh_histories=fresh,histories_per_second=fresh/seconds,
                 oracle=oracle.stats if oracle else None,updated_unix=time.time())
        write_json(directory/'progress.json',row)
        print(json.dumps(row),flush=True)
    complete=completed==total
    manifest.update(complete=complete,completed_histories=completed)
    write_json(directory/'manifest.json',manifest)
    return complete


def solve(root,name,target,paths,config,deadline,fixed_policy=None):
    from scripts.showdown_retention import retain_meta
    retain_meta(root)
    run=root/'solves'/name;run.mkdir(parents=True,exist_ok=True)
    if read_json(run/'complete.json'):return True
    if paused(root,deadline):return False
    status(root,'loading_columns',solve=name,target=target)
    g=Game(load(root/'baseline'))
    expected=len(paths)*len(g.public)*len(g.pairs)*2
    # A growing menu must not unexpectedly exhaust host RAM. This is a resource
    # stop, never a change to the menu or to continuation semantics.
    if expected>config.get('max_column_ram_gib',48)*2**30:
        status(root,'memory_budget_required',solve=name,required_column_gib=expected/2**30)
        return False
    store=Columns(g,paths,gather_workers=config.get('gather_workers',0),
                  layout=config.get('column_layout','columns'),loader_workers=config.get('column_loader_workers',0))
    fixed=None
    if fixed_policy is not None:
        from liars_poker.training.prefix_storage import load_prefix
        state=load_prefix(fixed_policy,device=g.device)
        fixed=state['average']
    s=FourCFR(g,store,target,seed=config['seed'],fixed=fixed)
    s.selected_leaf_lookup=config.get('selected_leaf_lookup',False)
    if config.get('gpu_single_column',False):
        staged=store.stage_single_column()
        print(json.dumps(dict(event='continuation_storage',solve=name,gpu_resident=staged,
                              layout=config.get('column_layout','columns'),
                              gather_workers=config.get('gather_workers',0))),flush=True)
    checkpoint=run/('checkpoint.pt.zst' if config.get('compressed_checkpoints',False) else 'checkpoint.pt')
    restore_path=checkpoint if checkpoint.exists() else run/'checkpoint.pt'
    if restore_path.exists():s.restore(restore_path)
    updates=config['diagnostic_updates'] if fixed_policy else config['updates']
    def room_to_save(export_path=None):
        budget=solve_save_budget(s,root/'baseline',export_path)
        if not budget['ok']:
            status(root,'disk_space_required',solve=name,target=target,
                   cfr_iteration=s.iteration,cfr_updates=updates,save_budget=budget)
        return budget['ok']
    next_snapshot=min(updates,(s.iteration//config['snapshot_every']+1)*config['snapshot_every'])
    if not room_to_save(run/f'policy_{next_snapshot:05d}'):return False
    last_save=time.time()
    saved_iteration=s.iteration if restore_path.exists() else None
    def save_checkpoint():
        nonlocal last_save,saved_iteration
        status(root,'checkpointing',solve=name,target=target,cfr_iteration=s.iteration,cfr_updates=updates)
        s.checkpoint(checkpoint);last_save=time.time();saved_iteration=s.iteration
    def export_policy(path):
        status(root,'exporting_policy',solve=name,target=target,cfr_iteration=s.iteration,cfr_updates=updates)
        start=time.perf_counter()
        s.export(path,root/'baseline',seat=1-target if fixed_policy else target)
        with (run/'publication_timings.jsonl').open('a') as out:
            out.write(json.dumps(dict(iteration=s.iteration,export_seconds=time.perf_counter()-start))+'\n')
    while s.iteration<updates and not paused(root,deadline):
        row=s.update(config['deals'],config['microbatch'],config['parent_batch'])
        with (run/'updates.jsonl').open('a') as out:out.write(json.dumps(row)+'\n')
        status(root,'cfr',solve=name,target=target,cfr_iteration=s.iteration,cfr_updates=updates,
               update_seconds=row['seconds'],menu_options=store.options)
        if s.iteration%config['snapshot_every']==0 or s.iteration==updates:
            if not room_to_save(run/f'policy_{s.iteration:05d}'):return False
            export_policy(run/f'policy_{s.iteration:05d}')
            save_checkpoint()
        elif time.time()-last_save>300:
            if not room_to_save():return False
            save_checkpoint()
    if not room_to_save():return False
    if saved_iteration!=s.iteration:save_checkpoint()
    if s.iteration<updates:return False
    policy=run/f'policy_{s.iteration:05d}'
    if not (policy/'READY.json').exists():export_policy(policy)
    write_json(run/'complete.json',dict(policy=str(policy),iteration=s.iteration,target=target,
               fixed_policy=str(fixed_policy) if fixed_policy else None,columns=list(map(str,paths))))
    retain_meta(root)
    return True


def interval(scores):
    n=len(scores);mean=float(scores.mean());se=float(scores.std(ddof=1)/np.sqrt(n)) if n>1 else 0.
    return dict(games=n,win_rate=mean,low=max(0.,mean-1.96*se),high=min(1.,mean+1.96*se))


def evaluate(root,name,policy_path,target,config,deadline):
    out=root/'evaluations'/name;out.mkdir(parents=True,exist_ok=True)
    if read_json(out/'summary.json').get('games',0)>=config['eval_games']:return True
    if paused(root,deadline):return False
    g=Game(load(policy_path));attacker=1-target
    scores=[np.load(p) for p in sorted(out.glob('scores_*.npy'))];done=sum(map(len,scores))
    while done<config['eval_games'] and not paused(root,deadline):
        count=min(8192,config['eval_games']-done)
        status(root,'evaluation',evaluation=name,target=target,games_done=done,games_total=config['eval_games'])
        u=counter_uniforms(config['seed']+100000,done,count,g.k+2,attacker)
        h=torch.searchsorted(g.hand_cdf[attacker],torch.as_tensor(u[:,0].copy(),device=g.device))
        values=1-g.play_draws(h,u[:,1:],attacker)
        path=out/f'scores_{done:09d}.npy';tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:np.save(f,values)
        tmp.replace(path);scores.append(values);done+=count
        write_json(out/'summary.json',dict(**interval(np.concatenate(scores)),target=target,policy=str(policy_path),
                                          metric='target win rate vs own full receding D1',updated_unix=time.time()))
    return done>=config['eval_games']


def optimized_replay(root,name,target_path,attacker_path,target,config,deadline,oracle_policy_path=None):
    """Actual playable optimized early attacker + frozen full D1 suffix."""
    out=root/'evaluations'/name;out.mkdir(parents=True,exist_ok=True)
    if read_json(out/'summary.json').get('games',0)>=config['eval_games']:return True
    if paused(root,deadline):return False
    defender=Game(load(target_path));early=Game(load(attacker_path));seat=1-target
    # Cross-policy replays must keep the original attacker's D1 beliefs fixed.
    # Actual outcome integration below still uses the newly evaluated defender.
    oracle=D1Oracle(load(oracle_policy_path) if oracle_policy_path is not None else defender.policy,seat)
    previous=[np.load(p) for p in sorted(out.glob('scores_*.npy'))];done=sum(map(len,previous))
    while done<config['eval_games'] and not paused(root,deadline):
        count=min(4096,config['eval_games']-done)
        # Conditional-target-hand integration, as in TensorD1Evaluator. Belief
        # tracks the actual target early policy; attacker actions reveal no cards.
        u=counter_uniforms(config['seed']+200000,done,count,defender.k+2,seat)
        hand=torch.searchsorted(defender.hand_cdf[seat],torch.as_tensor(u[:,0].copy(),device=defender.device))
        history=torch.zeros((count,defender.k),device=defender.device)
        belief=defender.blockers[seat][hand].clone();belief/=belief.sum(1,keepdim=True)
        ids=torch.arange(count,device=defender.device);result=torch.empty(count,device=defender.device,dtype=torch.float64)
        draws=torch.as_tensor(u[:,1:],device=defender.device)
        for depth in range(defender.k+1):
            if not len(ids):break
            actor=depth%2
            if actor==seat:
                if depth<4:
                    probs=early.actual_probs(history,hand,seat).double()
                    cdf=probs.cumsum(1)
                    action=(cdf<=draws[ids,depth,None]*cdf[:,-1:]).sum(1).clamp_max(defender.k)
                else:action=oracle.actions(history,hand)
            else:
                unique,inv=torch.unique(history,dim=0,return_inverse=True)
                p=defender.probabilities(unique,actor)[inv].double();p/=p.sum(-1,keepdim=True)
                masses=(p*belief[:,:,None]).sum(1);cdf=masses.cumsum(1)
                action=(cdf<=draws[ids,depth,None]*cdf[:,-1:]).sum(1).clamp_max(defender.k)
                belief*=p.gather(2,action[:,None,None].expand(-1,p.shape[1],1)).squeeze(2)
                belief/=belief.sum(1,keepdim=True)
            call=action==0
            if call.any():
                truth=defender.truth[seat][hand[call]].gather(2,defender.last(history[call])[:,None,None].expand(-1,belief.shape[1],1)).squeeze(2)
                result[ids[call]]=1-(belief[call]*(1-truth if actor==seat else truth)).sum(1)
            keep=~call
            ids,hand,history,belief,action=(v[keep] for v in (ids,hand,history,belief,action))
            if len(ids):history[torch.arange(len(ids),device=defender.device),action-1]=1
        if len(ids):raise RuntimeError('Replay horizon exceeded')
        values=result.cpu().numpy()
        if not np.isfinite(values).all():raise FloatingPointError('Invalid optimized replay')
        path=out/f'scores_{done:09d}.npy';tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:np.save(f,values)
        tmp.replace(path);previous.append(values);done+=count
        write_json(out/'summary.json',dict(**interval(np.concatenate(previous)),target=target,
            policy=str(target_path),attacker=str(attacker_path),
            oracle_policy=str(oracle_policy_path or target_path),
            metric=('target win rate vs saved optimized early + frozen historical D1' if oracle_policy_path is not None
                    else 'target win rate vs optimized early + own frozen D1'),updated_unix=time.time()))
        status(root,'optimized_replay',evaluation=name,target=target,games_done=done,games_total=config['eval_games'])
    return done>=config['eval_games']


def worker(root,deadline):
    config=read_json(root/'config.json')
    torch.set_num_threads(1)
    baseline=root/'baseline'
    if not column(root,'selfplay',baseline,'selfplay',None,config,deadline):return
    for seat in (0,1):
        if not column(root,f'call_p{seat+1}',baseline,'call',seat,config,deadline):return
    # The final candidate also receives its own optimized-start diagnostic;
    # the extra pass builds that column but does not train another candidate.
    for iteration in range(1,config['max_meta']+2):
        for seat in config.get('seat_order',[1,0]):
            previous=baseline if iteration==1 else Path(read_json(root/'solves'/f'p{seat+1}_{iteration-1:02d}'/'complete.json')['policy'])
            name=f'd1_p{seat+1}_{iteration-1:02d}'
            if not column(root,name,previous,'d1',seat,config,deadline):return
            # Reuse the newly built own-D1 column for the fair optimized-start
            # diagnostic of the PREVIOUS target, before training the next one.
            diagnostic=f'attack_p{seat+1}_{iteration-1:02d}'
            if not solve(root,diagnostic,seat,[root/'columns'/name],config,deadline,fixed_policy=previous):return
            attacker=Path(read_json(root/'solves'/diagnostic/'complete.json')['policy'])
            if not optimized_replay(root,diagnostic,previous,attacker,seat,config,deadline):return
            if iteration>config['max_meta']:continue
            paths=[root/'columns'/'selfplay',root/'columns'/f'call_p{seat+1}']
            paths += [root/'columns'/f'd1_p{seat+1}_{i:02d}' for i in range(iteration)]
            solve_name=f'p{seat+1}_{iteration:02d}'
            if not solve(root,solve_name,seat,paths,config,deadline):return
            candidate=Path(read_json(root/'solves'/solve_name/'complete.json')['policy'])
            if not evaluate(root,solve_name,candidate,seat,config,deadline):return
        write_json(root/'meta_completed.json',dict(iteration=min(iteration,config['max_meta']),updated_unix=time.time()))
    status(root,'complete')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--minutes',type=float,default=60)
    a=p.parse_args();root=a.root.resolve();root.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (root/'owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if shutil.disk_usage(root).free<12*2**30:
            status(root,'disk_space_required');return
        try:worker(root,time.time()+a.minutes*60)
        except Exception as error:
            status(root,'error',error=repr(error));raise
        if read_json(root/'status.json').get('stage') not in ('complete','disk_space_required','memory_budget_required'):status(root,'yielded')


if __name__=='__main__':main()
