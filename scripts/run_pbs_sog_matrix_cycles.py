"""Self-play learning with an explicit learned continuation game.

Each cycle freezes the continuation matrices, collects their actual search
inputs, solves those PBSs, then fits a new continuation. Half the label budget
refreshes old inputs. Fitting samples half fresh/refreshed and half all replay.
Evaluation opponents are never used to collect labels or select training rows.
"""
import argparse,collections,gc,itertools,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from types import SimpleNamespace
from scripts.benchmark_pbs_block_d1 import setup
from scripts import run_pbs_sog as old
from scripts import pbs_sog_v2_search as capture_module
from scripts.pbs_sog import SOGPolicy
from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine as ExplicitChoiceEngine,FastExplicitChoiceSearch as ExplicitChoiceSearch
from scripts.pbs_sog_learning_lab import model,FitData,diverse_rows
from scripts.run_pbs_sog_small_cycles import RecordingSearch
from scripts.pbs_sog_evaluation import play
from scripts.pbs_sog_stable_d1 import StableActualD1
from scripts.screen_pbs_sog_matrix_fit import metric
from scripts.pbs55_runtime import Opponent55
from scripts.pbs_sog_matrix_recipe import EarlyBudgetMixin,BudgetChoiceSearch,damp_payoffs
LAB=Path('artifacts/pbs_sog_learning_lab_20261121')


class MatrixRecordingSearch(EarlyBudgetMixin,RecordingSearch):
    def solve(self,*args,**kwargs):
        previous=capture_module.SOGEngine;capture_module.SOGEngine=ExplicitChoiceEngine
        try:return super().solve(*args,**kwargs)
        finally:capture_module.SOGEngine=previous


def main(a):
    assert a.cycles>=0,'Use zero cycles for indefinite learning; negative counts are invalid'
    assert 0<a.matrix_step<=1 and a.eval_every>=1
    out=LAB/a.tag;out.mkdir(exist_ok=True);old.OUT=out;old.REPORT=out/'report.md'
    if a.resume:
        assert (out/'checkpoint.pt').exists(),'Resume requires the saved cycle checkpoint'
        assert not (out/'STOP_AFTER_CYCLE').exists(),'Boundary stop has not been acknowledged'
    else:
        assert not (out/'checkpoint.pt').exists(),'Finite pilot already has a checkpoint; inspect before rerunning'
    d,t,c=setup();initial=torch.load(out/'checkpoint.pt' if a.resume else LAB/(a.from_checkpoint or f'{a.initial}.pt'),map_location='cpu',weights_only=False)
    assert initial['arch']=='matrix_choice'
    net=model(d,t,c,initial['arch'],state=initial['model']);opt=torch.optim.Adam(net.parameters(),lr=a.lr)
    if not a.legacy_d1:old.ActualD1=StableActualD1
    if a.batch_gate:
        net.requires_grad_(False);uniform=d.new_full((a.batch,len(d)),1/len(d));torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            q=ExplicitChoiceSearch(d,t,net,updates=32).solve(old.history_for(14,0),uniform,uniform)
            for p in q.p:torch.testing.assert_close(p,p[:1].expand_as(p),rtol=2e-5,atol=2e-6)
        old.log(stage='batch_gate',batch=a.batch,metrics=q.metrics,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        return
    replay=[]
    for name in ('labels.pt','expanded_labels.pt','query_coverage_labels.pt'):
        replay.extend(torch.load(LAB/name,map_location='cpu',weights_only=False))
    frozen_original_rows=list(replay[:1024]);first_cycle=0
    if a.from_checkpoint or a.resume:
        if a.resume:
            completed=[json.loads(line) for line in (out/'evaluations.jsonl').read_text().splitlines() if line.strip()]
            events=[json.loads(line) for line in (out/'events.jsonl').read_text().splitlines() if line.strip()]
            assert any(row['round']==initial['cycle'] and row['opponent']=='D1' for row in completed) or any(
                row['stage']=='evaluation_skipped' and row['cycle']==initial['cycle'] for row in events), 'Evaluate or explicitly skip the saved cycle before resuming'
        replay=initial['replay'];opt.load_state_dict(initial['optimizer'])
        for group in opt.param_groups:group['lr']=a.lr
        first_cycle=initial['cycle']+1
    del initial
    old.atomic(out/'recipe.json',vars(a));hybrid=None
    cycles=itertools.count(first_cycle) if a.cycles==0 else range(first_cycle,first_cycle+a.cycles)
    search_kw=dict(early_extra_edges=a.early_extra_edges,early_plies=a.early_plies)
    for cycle in cycles:
        net.requires_grad_(False);pool={};rng=np.random.default_rng(a.seed+cycle*100000);start=time.perf_counter()
        old.log(stage='cycle_start',cycle=cycle,collection_games=a.games)
        search=MatrixRecordingSearch(d,t,net,pool,cycle,a.updates,**search_kw);uniform=d.new_full((1,len(d)),1/len(d))
        with torch.no_grad():opening=search.solve(0,uniform,uniform,updates=a.opening_updates)
        players=[SOGPolicy(search,s,opening) for s in (0,1)]
        for game in range(a.games):
            with torch.no_grad():play(d,t,players,rng)
            old.log(stage='collect',cycle=cycle,game=game+1,games=a.games,queries=len(pool),seconds=time.perf_counter()-start)
        del players,search,opening;gc.collect();torch.cuda.empty_cache()
        captured=diverse_rows(list(pool.values()),min(a.labels//2,len(pool)),seed=100+cycle)
        refreshed=diverse_rows(replay,min(a.labels-len(captured),len(replay)),seed=900+cycle)
        rows=list({r['key']:dict(r,label_origin=origin) for origin,group in [('refresh',refreshed),('new_query',captured)] for r in group}.values())
        old.save(out/f'queries_{cycle:02d}.pt',rows)
        groups=collections.defaultdict(list)
        for r in rows:groups[r['last'],r['actor']].append(r)
        data=[];label_start=time.perf_counter()
        if a.mixed_span:
            from scripts.pbs_sog_batched_teachers import mixed_teacher_batches
            for labelled,details in mixed_teacher_batches(d,t,net,rows,updates=a.teacher_updates,
                    batch=a.batch,span=a.mixed_span,generation=cycle+1,
                    gap_target=a.teacher_gap,max_updates=a.teacher_max_updates,
                    extra_edges=a.teacher_extra_edges,relative_average=a.relative_teachers):
                data.extend(labelled);old.save(out/f'labels_{cycle:02d}.pt',data)
                old.log(stage='labels',cycle=cycle,completed=len(data),requested=len(rows),
                    details=details,seconds=time.perf_counter()-label_start)
        else:
            for key,rr in sorted(groups.items(),key=lambda item:-len(item[1])):
                for begin in range(0,len(rr),a.batch):
                    bb=rr[begin:begin+a.batch];x=torch.stack([r['x'] for r in bb]).to(d);y=torch.stack([r['y'] for r in bb]).to(d)
                    with torch.no_grad():
                        q=ExplicitChoiceSearch(d,t,net,updates=a.teacher_updates).solve(old.history_for(*key),x,y)
                        # Both heads evaluate the SAME averaged complete strategy,
                        # including the frontier choices, not alternating profiles.
                        masses=(y@d.T,x@d)
                        target=tuple(q.values[s][:,0]/masses[s].clamp_min(1e-30) for s in (0,1))
                        assert all(torch.isfinite(v).all() and v.abs().max()<=1.001 for v in target)
                        joint=(x*masses[0]).sum(1)
                        z=((target[0]*x*masses[0]).sum(1)+(target[1]*y*masses[1]).sum(1))/joint.clamp_min(1e-30)
                        assert float(z.abs().max())<2e-5
                        for i,r in enumerate(bb):data.append(dict(r,v0=target[0][i].cpu(),v1=target[1][i].cpu(),teacher_updates=a.teacher_updates,
                            generation=cycle+1,target='explicit_game_average_policy'))
                    old.save(out/f'labels_{cycle:02d}.pt',data)
                    old.log(stage='labels',cycle=cycle,completed=len(data),requested=len(rows),last=key[0],batch=len(bb),
                        local_gap=q.metrics['entered_leaf_game_gap_mean'],zero_sum_error=float(z.abs().max()),seconds=time.perf_counter()-label_start)
                    del q,target,x,y;gc.collect();torch.cuda.empty_cache()
        old.log(stage='data_composition',cycle=cycle,queries=len(pool),labels=len(data),
            origins=dict(collections.Counter(r['label_origin'] for r in data)),
            sources=dict(collections.Counter(r['source'] for r in data)),plies=dict(collections.Counter(r['ply'] for r in data)),
            distinct_histories=len({r['history'] for r in data}),label_seconds=time.perf_counter()-label_start)
        replay=list({r['key']:r for r in replay+data}.values())
        cache=FitData(model(d,t,c,'small'),replay,build_features=False);new_keys={r['key'] for r in data}
        def subset(ids,keys):return ids[torch.tensor([replay[i]['key'] in keys for i in ids.cpu().tolist()],device=d.device)]
        reference=FitData(model(d,t,c,'small'),frozen_original_rows,build_features=False)
        fresh_train=subset(cache.train,new_keys);fresh_valid=subset(cache.valid,new_keys)
        assert len(fresh_train)>0
        previous_correction=net.correction.detach().clone()
        net.requires_grad_(True);fit_start=time.perf_counter()
        for step in range(a.fit_steps+1):
            if step in (0,250,1000,2000,4000) or step==a.fit_steps:
                old.log(stage='fit',cycle=cycle,step=step,seconds=time.perf_counter()-fit_start,
                    train=metric(net,cache,cache.train),valid=metric(net,cache,cache.valid),
                    original_valid=metric(net,reference,reference.valid),fresh_valid=metric(net,cache,fresh_valid) if len(fresh_valid) else None)
            if step==a.fit_steps:break
            ix=torch.cat((fresh_train[torch.randint(len(fresh_train),(64,),device=d.device)],
                          cache.train[torch.randint(len(cache.train),(64,),device=d.device)]))
            raw=net.predict(cache.last[ix],cache.x[ix],cache.y[ix],cache.actor[ix],bounded=False)
            loss=(torch.nn.functional.smooth_l1_loss(raw,cache.target[ix],reduction='none')*cache.weights[ix]).sum(1).mean()
            loss=loss+.001*net.correction.square().mean();assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        net.requires_grad_(False);damp_payoffs(net,previous_correction,a.matrix_step)
        if a.matrix_step<1:old.log(stage='damped_fit',cycle=cycle,fraction=a.matrix_step,
            train=metric(net,cache,cache.train),original_valid=metric(net,reference,reference.valid),
            fresh_valid=metric(net,cache,fresh_valid) if len(fresh_valid) else None)
        del previous_correction
        state=dict(arch='matrix_choice',model={'correction':net.correction.detach().cpu()},cycle=cycle,
            policy_config=dict(search_kw,updates=a.updates,opening_updates=a.opening_updates),
            valid=dict(weighted_rmse=metric(net,reference,reference.valid)))
        old.save(out/f'policy_{cycle:02d}.pt',state)
        old.save(out/'checkpoint.pt',dict(**state,optimizer=opt.state_dict(),replay=replay,config=vars(a)))
        old.log(stage='cycle_complete',cycle=cycle,new_labels=len(data),replay=len(replay),seconds=time.perf_counter()-start)
        del cache,reference,pool;gc.collect();torch.cuda.empty_cache()
        # First cycle of a new run is always evaluated. Other skips are explicit
        # checkpoint boundaries; a later resume may safely start after one.
        if cycle!=first_cycle and (cycle+1)%a.eval_every and not (out/'STOP_AFTER_CYCLE').exists():
            old.log(stage='evaluation_skipped',cycle=cycle,every=a.eval_every)
            continue
        if hybrid is None:hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
        search=BudgetChoiceSearch(d,t,net,updates=a.updates,**search_kw)
        with torch.no_grad():opening=search.solve(0,uniform,uniform,updates=a.opening_updates)
        args=SimpleNamespace(**(vars(a)|{'seed':a.seed-(cycle+1)*100000}))
        old.evaluate(args,d,t,net,rng,cycle,hybrid,'D1',shared=(search,opening))
        del search,opening;gc.collect();torch.cuda.empty_cache()
        if (out/'STOP_AFTER_CYCLE').exists():break
    old.log(stage='complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--initial',default='matrix_choice_4000_211101');p.add_argument('--tag',default='matrix_cycles')
    p.add_argument('--cycles',type=int,default=2,help='Number of learning cycles; 0 continues indefinitely until STOP_AFTER_CYCLE.')
    p.add_argument('--games',type=int,default=48);p.add_argument('--labels',type=int,default=1024)
    p.add_argument('--seed',type=int,default=2026112103);p.add_argument('--d1-games',type=int,default=32);p.add_argument('--eval-games',type=int,default=16)
    p.add_argument('--opening-updates',type=int,default=4096);p.add_argument('--updates',type=int,default=512)
    p.add_argument('--teacher-updates',type=int,default=512);p.add_argument('--fit-steps',type=int,default=4000)
    p.add_argument('--batch',type=int,default=32);p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--mixed-span',type=int,default=0,help='Share teacher trees/graphs within claim bins; 0 retains independent groups.')
    p.add_argument('--teacher-gap',type=float,default=0.,help='Optional fixed-game gap target; double batch updates to --teacher-max-updates.')
    p.add_argument('--teacher-max-updates',type=int,default=512)
    p.add_argument('--teacher-extra-edges',type=int,default=4096)
    p.add_argument('--relative-teachers',action='store_true',help='Complete zero-own-reach frontier averages by relative reach.')
    p.add_argument('--early-extra-edges',type=int,default=0,help='Optional larger public-tree budget at early anchors.')
    p.add_argument('--early-plies',type=int,default=3)
    p.add_argument('--matrix-step',type=float,default=1.,help='Fraction of newly fitted bounded payoff used in the deployed continuation.')
    p.add_argument('--eval-every',type=int,default=1)
    p.add_argument('--from-checkpoint',default='',help='LAB-relative saved state including replay and optimizer; use a NEW output tag.')
    p.add_argument('--resume',action='store_true',help='Continue this tag after a fully evaluated cycle; preserve replay, optimizer, policies and logs.')
    p.add_argument('--legacy-d1',action='store_true')
    p.add_argument('--batch-gate',action='store_true')
    try:main(p.parse_args())
    except Exception:old.log(stage='failed',error=traceback.format_exc());raise
