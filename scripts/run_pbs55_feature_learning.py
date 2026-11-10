"""Feature-learning follow-up: explicit CALL inputs, continuing audited replay."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import copy
import gc
import json
import math
import shutil
import sys
import time
import traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_pipeline_runtime import (ResearchSearch as RefreshSearch,
    ResearchRefreshEngine as RefreshEngine, ResearchQuerySearch as QuerySearch,
    ResearchQueryEngine as QueryEngine, load_research_model)
from scripts.pbs55_mixed_collection import collect
from scripts.pbs55_weighted_learning import fit_weighted,hand_weights
from scripts.pbs55_query_learning import QueryCapture,Replay,label_queries,subset,FIELDS
from scripts.pbs_halfstep_queries import BothPhaseCapture
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_budget_precision import summarize_pools,pool_seeds
from scripts.run_pbs30 import save,atomic_json


def config_changes(previous,current):
    """Allow a logged time-budget extension, without silently changing the recipe."""
    normalized=copy.deepcopy(previous)
    changes={}
    if 'phase2' not in normalized and 'phase2' in current:
        normalized['phase2']=current['phase2'];changes['phase2']=current['phase2']
    if normalized.get('hours')!=current.get('hours'):
        old,new=normalized['hours'],current['hours']
        if not math.isfinite(new) or new<=old:
            raise ValueError('A saved run can only extend its finite active-time budget')
        normalized['hours']=new;changes['hours']={'from':old,'to':new}
    if normalized!=current:
        raise ValueError('Resume configuration changes more than the approved budget/phase migration')
    return changes


def training_deadline(hours):
    return max(1,(hours*60-30))*60


def final_label(evaluations,round_number):
    finals=[e for e in evaluations if e['label']=='final']
    return ('final' if not finals or finals[0]['round']==round_number
            else f'final_r{round_number:04d}')


@torch.no_grad()
def fixed_score(net,data):
    errors=[[],[]];uniform=[[],[]]
    for begin in range(0,len(data['last']),1024):
        ids=slice(begin,begin+1024)
        x,y=data['x'][ids].to(net.deal.device),data['y'][ids].to(net.deal.device)
        predicted=net(data['last'][ids].to(net.deal.device),x,y,data['actor'][ids].to(net.deal.device))
        weights=hand_weights(net.deal,x,y)
        for s in (0,1):
            e=(predicted[s]-data[f'v{s}'][ids].to(net.deal.device)).square()
            errors[s].append((e*weights[s]).sum(1));uniform[s].append(e.mean(1))
    seat=[float(torch.cat(v).mean().sqrt()) for v in errors]
    return dict(all=(sum(v*v for v in seat)/2)**.5,seats=seat,
                uniform_seats=[float(torch.cat(v).mean().sqrt()) for v in uniform],rows=len(data['last']),
                note='Fixed early bootstrap labels; stability diagnostic, not equilibrium ground truth.')


@torch.no_grad()
def tune(d,t,net,log,updates=256):
    results=[];selected=[]
    for last,candidates in ((8,(4,8,16,32,64,128,256)),(30,(8,16,32,64,128,256,512)),(52,(32,64,128,256,512,1024))):
        rows=[]
        for batch in candidates:
            engine=None
            try:
                gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                tree=SharedMassTree(d,t,last,0,depth=2)
                engine=RefreshEngine(tree,net,batch,refresh=4)
                x=torch.rand(batch,len(d),device=d.device);x/=x.sum(1,keepdim=True)
                y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
                engine.run(x,y,32);torch.cuda.synchronize();start=time.perf_counter()
                engine.run(x,y,updates);torch.cuda.synchronize();seconds=time.perf_counter()-start
                r=dict(last=last,batch=batch,seconds=seconds,ms_per_root_update=1000*seconds/batch/updates,
                       peak_gib=torch.cuda.max_memory_allocated()/2**30)
                rows.append(r);results.append(r);log(kind='batch_sweep',**r)
            except torch.cuda.OutOfMemoryError:
                log(kind='batch_sweep_oom',last=last,batch=batch);break
            finally:
                del engine;gc.collect();torch.cuda.empty_cache()
        eligible=[r for r in rows if r['peak_gib']<25]
        if not eligible:raise RuntimeError('No batch passed the memory margin')
        best=min(eligible,key=lambda r:r['ms_per_root_update'])
        # Smallest batch within 5% of best keeps sparse public groups cheap.
        selected.append(min(r['batch'] for r in eligible if r['ms_per_root_update']<=1.05*best['ms_per_root_update']))
    return dict(batches=selected,results=results)


@torch.no_grad()
def preflight(d,t,net,out,log,tuning_path):
    initial=copy.deepcopy(net.state_dict());checks=[]
    for actor in (0,1):
        tree=SharedMassTree(d,t,35,actor,depth=2)
        capture=QueryCapture(d.device,55331+actor)
        base=RefreshEngine(tree,net,4,refresh=4)
        query=QueryEngine(tree,net,4,refresh=4,capture=capture)
        x=torch.rand(3,len(d),device=d.device);x/=x.sum(1,keepdim=True)
        y=torch.rand_like(x);y/=y.sum(1,keepdim=True);draws=torch.tensor([7,29,61],device=d.device)
        rng=torch.cuda.get_rng_state()
        a=base.run(x,y,64,draws,trace=True);b=query.run(x,y,64,draws,trace=True)
        for k in ('sampled_policy','trace'):torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
        for av,bv in zip(a['values'],b['values']):torch.testing.assert_close(av,bv,rtol=0,atol=0)
        assert torch.equal(rng,torch.cuda.get_rng_state()) and capture.finish() is not None
        checks.append(dict(actor=actor,policy_bitwise=True,targets_bitwise=True,rng_unchanged=True))
        del base,query,a,b;gc.collect();torch.cuda.empty_cache()
    measured=json.loads(Path(tuning_path).read_text())
    tuning=dict(batches=measured['training_batches'],results=measured['rows'])
    capture=QueryCapture(d.device,3331)
    search=QuerySearch(d,t,net,capture=capture,refresh=4,batches=tuning['batches'],adaptive=True)
    fresh,col=collect(search,64,64,log,strong_updates=64,opening_updates=128)
    queries=capture.finish();search.clear();capture.enabled=False
    result,qstats=label_queries(search,queries,log,20,updates=64,max_rows=64)
    replay=Replay(capacity=2000,recent=500);replay.add(fresh,1,0)
    assert result is not None
    replay.add(result[0],1,1);search.clear()
    opt=torch.optim.Adam(net.parameters(),lr=3e-5)
    with torch.enable_grad():
        fit=fit_weighted(net,opt,[{k:replay.data[k] for k in FIELDS}],steps=100,diagnostics=True,
            sampling_weights=replay.weights(1),validation_mask=replay.data['validation'],lr=3e-5,log=log)
    # Saved-state round trip is CPU-only and does not touch production replay.
    save(out/'smoke_checkpoint.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),replay=replay.state_dict()))
    loaded=torch.load(out/'smoke_checkpoint.pt',weights_only=False,map_location='cpu')
    assert len(loaded['replay']['data']['last'])==len(replay.data['last'])
    net.load_state_dict(initial);net.eval()
    result=dict(passed=True,checks=checks,tuning=tuning,smoke_collection=col,smoke_queries=qstats,smoke_fit=fit,
                initial_model_restored=True,production_optimizer_and_replay='not yet created')
    atomic_json(out/'preflight.json',result)
    return result


def main(a):
    import fcntl
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    arguments={k:v for k,v in vars(a).items() if k not in ('preflight_only','pilot_rounds')}
    model_info=torch.load(a.initial_model,map_location='cpu',weights_only=False)
    architecture=dict(variant=model_info['variant'],head=model_info['head'],width=model_info.get('width',512))
    del model_info
    measured=json.loads(Path(a.tuning).read_text())
    config=dict(**arguments,fresh_start=False,architecture=architecture,training_refresh=4,
                ordinary_updates=1024,opening_updates=2048,query_updates=1024,
                evaluation_updates=4096,evaluation_refresh=4,evaluation_batches=measured['evaluation_batches'],
                replay_capacity=200000,replay_recent_rows=50000,sampling_shares=[.25,.5,.25],
                recent_weight_rows=20000,query_budget_relative_to_collection=.35,refresh_budget_relative_to_collection=.10,
                fit_steps=16000,fit_lr=1e-4,fit_batch=1024,hand_coverage_floor=.1,
                phase2=dict(from_round=2,both_halfstep_queries=True,refresh_validation_labels=True),
                evaluation='128/seat after45 training minutes,256 after each2 training hours,final512 independent streams',
                recipe_text='Audited CALL/range-feature model initialized from the named frozen-data fit, with existing200k replay and its Adam. '
                    'New on-policy data: depth2/1024 updates,2048 opening,refresh4;2048-4096 trajectories/round. '
                    '35% extra search-query labels and10% old-label refresh relative to collection time. '
                    '16k maximum fit steps,LR1e-4,persistent Adam,hashed holdouts. Evaluation4096/refresh4 vs hybrid74k only.')
    config_path=out/'config.json'
    if config_path.exists():
        previous=json.loads(config_path.read_text())
        if previous!=config:
            changes=config_changes(previous,config)
            if 'phase2' in changes:
                atomic_json(out/'config_pilot.json',previous)
                atomic_json(out/'config_change_after_pilot.json',dict(added=config['phase2'],
                    reason='Half-step probe found different query beliefs; relabel held-out groups without moving them into training.'))
            if 'hours' in changes:
                atomic_json(out/f'config_before_{a.hours:g}h_extension.json',previous)
                atomic_json(out/f'extension_to_{a.hours:g}h.json',dict(changes=changes,
                    utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                    reason='User requested continued learning from the completed checkpoint; recipe unchanged.'))
    atomic_json(config_path,config)
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1);torch.manual_seed(a.seed)
        torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
        d,t,c=game55('cuda');net,initial=load_research_model(a.initial_model,d,t,c)
        active=dict(round=0,training_seconds=0.,evaluation_seconds=0.,elapsed_seconds=0.,targets=0,
                    accepted_rounds=0,query_targets=0,replay_rows=0)
        history=[];evaluations=[];done_checks=[];fixed=None;episodes=2048
        def log(**kw):
            event={**active,**kw,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
            atomic_json(out/'status.json',event)
            with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
            print(json.dumps(event),flush=True)
        replay=Replay();opt=torch.optim.Adam(net.parameters(),lr=1e-4)
        if (out/'checkpoint.pt').exists():
            z=torch.load(out/'checkpoint.pt',weights_only=False,map_location='cpu')
            net.load_state_dict(z['model']);opt.load_state_dict(z['optimizer']);replay.load_state_dict(z['replay'])
            active,history,evaluations,done_checks,fixed,episodes,batches=(z[k] for k in
                ('active','history','evaluations','done_checks','fixed','episodes','batches'))
            del z
            if active.get('completed'):
                if active['elapsed_seconds']>=training_deadline(a.hours):
                    log(kind='completed',note='Already finished');return
                active.pop('completed')
                log(kind='budget_extended',hours=a.hours,note='Preserved model, optimizer, replay, round numbering and prior evaluations.')
        else:
            if not (out/'preflight.json').exists():
                log(kind='preflight');preflight(d,t,net,out,log,a.tuning)
            else:assert json.loads((out/'preflight.json').read_text())['passed']
            if a.preflight_only:return
            # Restore the exact fitted model after smoke tests, with its optimizer.
            net.load_state_dict(initial['model']);opt.load_state_dict(initial['optimizer'])
            parent=torch.load(a.replay_checkpoint,map_location='cpu',weights_only=False)
            replay.load_state_dict(parent['replay'])
            offset=int(parent['active']['round']);replay.data['birth']-=offset
            atomic_json(out/'replay_provenance.json',dict(path=a.replay_checkpoint,source_round=offset,
                rows=len(replay.data['last']),birth_offset=-offset,validation_groups_unchanged=True))
            del parent
            batches=json.loads((out/'preflight.json').read_text())['tuning']['batches']
            save(out/'initial_model.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),seed=a.seed,**architecture))
        del initial
        started=time.perf_counter();prior_elapsed=active['elapsed_seconds']
        def elapsed():return prior_elapsed+time.perf_counter()-started
        def persist():
            active['elapsed_seconds']=elapsed();active['replay_rows']=0 if replay.data is None else len(replay.data['last'])
            save(out/'checkpoint.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),replay=replay.state_dict(),
                active=active,history=history,evaluations=evaluations,done_checks=done_checks,fixed=fixed,
                episodes=episodes,batches=batches,config=config))
            atomic_json(out/'summary.json',dict(config=config,active=active,training=history,evaluations=evaluations))
            atomic_json(out/'precision_queue.json',dict(note=config['recipe_text']+' '+config['evaluation']+
                '. From round2: capture both alternating half-step query distributions; refreshed validation groups stay held out'+
                '. Save and finish at the configured active-time budget; VM remains available. No training against the reference opponent.'))
        coefficients=json.loads(Path('artifacts/pbs55_leaf_refresh_round49_20261107/config.json').read_text())['coefficients']
        reference=json.loads(Path('artifacts/pbs55_fresh_data_20261108/summary.json').read_text())['evaluations'][-1]
        reference=dict(reference,reference_name='Original fresh-data round43')
        atomic_json(out/'historical_reference.json',reference)
        def assess(label,pools):
            if any(e['label']==label for e in evaluations):return
            gc.collect();torch.cuda.empty_cache();began=time.perf_counter()
            cpu_rng,cuda_rng=torch.get_rng_state(),torch.cuda.get_rng_state()
            search=RefreshSearch(d,t,net,refresh=4,batches=measured['evaluation_batches'],adaptive=True);opponent=Opponent55()
            folder=out/f'eval_r{active["round"]:04d}_{label}';folder.mkdir(exist_ok=True)
            # Final streams are wholly separate from every early inspection.
            seeds=pool_seeds(8110801+1400000000+(700000000 if label.startswith('final') else 0),pools)
            rows=[];log(kind='evaluation_start',label=label,total_per_seat=pools*128)
            try:
                for i,seed in enumerate(seeds):
                    path=folder/f'pool_{i:03d}.json'
                    if path.exists():r=json.loads(path.read_text())
                    else:
                        r=evaluate_claim_order(search,opponent,128,log,updates=4096,seed=seed,coefficients=coefficients)
                        r.update(model_round=active['round'],leaf_refresh=4);atomic_json(path,r)
                    assert r['complete'] and r['seed']==seed and r['model_round']==active['round']
                    rows.append(r);search.clear()
                    record=summarize_pools({4096:rows},coefficients)['evaluations'][0]
                    record.update(round=active['round'],label=label,training_seconds=active['training_seconds'],
                        cumulative_targets=active['targets'],refresh=4,metric='fixed-opponent head-to-head; not exploitability')
                    atomic_json(out/'evaluation_progress.json',record)
                    log(kind='evaluation_pool',label=label,completed_per_seat=128*len(rows),total_per_seat=pools*128,
                        balanced_win_percent=record['balanced_win_percent'],balanced_ci95=record['balanced_ci95'])
                evaluations.append(record);atomic_json(folder/'result.json',record)
                active['evaluation_seconds']+=sum(r['seconds'] for r in rows)
            finally:
                search.clear();del search,opponent;gc.collect();torch.cuda.empty_cache()
                torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(cuda_rng)
            done_checks.append(label);persist();log(kind='evaluation_complete',result=record,seconds=time.perf_counter()-began)
        persist();log(kind='fresh_training_start',batches=batches,episodes=episodes)
        while elapsed()<training_deadline(a.hours):
            if (out/'PAUSE').exists():persist();log(kind='paused');return
            if shutil.disk_usage(out).free<12*2**30:persist();log(kind='disk_guard');return
            if active['training_seconds']>=2700 and 'early' not in done_checks:assess('early',1);continue
            due=int(active['training_seconds']//7200)
            if due and f'check{due}' not in done_checks:assess(f'check{due}',2);continue
            r=active['round']+1;torch.manual_seed(a.seed+1009*r)
            began=time.perf_counter();capture=(BothPhaseCapture if r>=2 else QueryCapture)(d.device,a.seed+7919*r)
            search=QuerySearch(d,t,net,capture=capture,refresh=4,batches=batches,adaptive=True)
            log(kind='collection_start',collecting_round=r,episodes=episodes,updates=1024,opening_updates=2048)
            fresh,col=collect(search,episodes,1024,log,strong_updates=1024,opening_updates=2048)
            # The final forced CALL is evaluated analytically, never by the net.
            nonterminal=fresh['last']<t.shape[-1]-1
            col['terminal_rows_omitted']=int((~nonterminal).sum())
            fresh=subset(fresh,nonterminal);col['targets']=len(fresh['last'])
            queries=capture.finish();capture.enabled=False;search.clear()
            save(out/f'roots{r:04d}.pt',fresh)
            replay.add(fresh,r,0)
            result,qstats=label_queries(search,queries,log,.35*col['seconds'],seed=a.seed+r)
            if result is not None:
                query_data,indices=result;replay.add(query_data,r,1);save(out/f'queries{r:04d}.pt',query_data)
            # Old positions can get new labels; replace instead of duplicating them.
            old=replay.refresh_candidates(r,limit=1024,include_validation=r>=2)
            refreshed,refresh_stats=label_queries(search,old,log,.10*col['seconds'],max_rows=1024,seed=a.seed+100+r)
            if refreshed is not None:
                labels,indices=refreshed;replay.update(old['replay_index'][indices],labels,r)
            qstats.update(captured=capture.seen,candidates=0 if queries is None else len(queries['last']),old_refresh=refresh_stats)
            search.clear();del search,capture,queries,result,refreshed;gc.collect();torch.cuda.empty_cache()
            if fixed is None:
                ids=replay.data['validation'].nonzero().flatten()
                ids=ids[torch.randperm(len(ids),generator=torch.Generator().manual_seed(a.seed))[:256]]
                fixed={k:replay.data[k][ids].clone() for k in FIELDS}
                save(out/'fixed_diagnostic.pt',fixed)
            before=fixed_score(net,fixed)
            fit=fit_weighted(net,opt,[{k:replay.data[k] for k in FIELDS}],steps=16000,lr=1e-4,
                sampling_weights=replay.weights(r),validation_mask=replay.data['validation'],diagnostics=True,
                fresh_mask=replay.data['birth']==r,log=log)
            after=fixed_score(net,fixed)
            active['round']=r;active['training_seconds']+=time.perf_counter()-began
            active['targets']+=col['targets']+qstats['roots'];active['query_targets']+=qstats['roots']
            active['accepted_rounds']+=int(fit['accepted']);active['replay_rows']=len(replay.data['last'])
            record=dict(round=r,training_seconds=active['training_seconds'],cumulative_targets=active['targets'],
                collection=col,teacher=qstats,fit=fit,replay_rows=active['replay_rows'],fixed_before=before,fixed_after=after,
                accepted_rounds=active['accepted_rounds'])
            history.append(record)
            save(out/f'round{r:04d}.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),round=r,
                architecture='pipeline_research',**architecture,active=dict(active)))
            # Larger real collections, never a shrink back to a few hundred episodes.
            episodes=min(4096,max(2048,512*round(episodes*900/max(col['seconds'],1)/512)))
            persist();log(kind='round_complete',**record,next_episodes=episodes)
            if a.pilot_rounds and r>=a.pilot_rounds:
                assess(f'pilot{r}',1);persist();log(kind='pilot_complete',note='Checkpoint remains resumable; awaiting research review.');return
            if r==2:
                # Recheck after early policy changes, including high batch sizes.
                tuning=tune(d,t,net,log,updates=128);batches=tuning['batches']
                atomic_json(out/'retune_round2.json',tuning);persist()
        assess(final_label(evaluations,active['round']),4);active['completed']=True;persist()
        log(kind='completed',note='Feature-learning run saved; VM retained; no automatic older-run resume.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs55_call_features_20261109')
    p.add_argument('--initial-model',required=True)
    p.add_argument('--replay-checkpoint',default='artifacts/pbs55_fresh_data_20261108/checkpoint.pt')
    p.add_argument('--tuning',default='artifacts/pbs55_pipeline_20261109/tuning/tuning.json')
    p.add_argument('--hours',type=float,default=6);p.add_argument('--seed',type=int,default=8110901)
    p.add_argument('--pilot-rounds',type=int,default=0,help='Stop after this round and one128/seat evaluation; operational flag, excluded from config.')
    p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    try:main(a)
    except Exception:
        out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
        atomic_json(out/'status.json',dict(kind='failed',error=traceback.format_exc(),
            utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        raise
