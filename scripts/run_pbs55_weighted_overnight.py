"""Self-play PBS learning with strong teachers; hybrid used ONLY for evaluation."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,math,shutil,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_compact_runtime import SharedCompactValue
from scripts.pbs55_bounded_value import BoundedCompactValue
from scripts.pbs55_mixed_collection import BatchedSearch,collect,deepen_targets
from scripts.pbs55_weighted_learning import fit_weighted
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_match_controls import summarize_controlled
from scripts.run_pbs30 import atomic_json,save


def main(a):
    import fcntl
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    pilot=Path('artifacts/pbs55_learning_20261107')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert json.loads((pilot/'final_gate.json').read_text())['passed'],'Final policy/efficiency gate must pass'
        torch.set_num_threads(1);torch.manual_seed(a.seed)
        torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
        d,t,c=game55('cuda')
        source=out/'checkpoint.pt'
        bound_gate=pilot/'bounded_gate.json'
        use_bounds=bound_gate.exists() and json.loads(bound_gate.read_text())['passed']
        initial=pilot/('bounded_resume.pt' if use_bounds else 'pilot_resume.pt')
        z=torch.load(source if source.exists() else initial,map_location='cpu',weights_only=False)
        bounded=bool(z['recipe'].get('bounded',False))
        net=(BoundedCompactValue if bounded else SharedCompactValue)(d,t,c).to(d.device).eval()
        opt=torch.optim.Adam(net.parameters(),lr=1e-4)
        net.load_state_dict(z['model']);opt.load_state_dict(z['optimizer']);replay=z['replay']
        recipe=z.get('recipe');assert recipe and recipe['passed'],'Learning gate must pass before long run'
        active=z.get('active',dict(round=0,training_seconds=0.,evaluation_seconds=0.,targets=0,accepted_rounds=0,rejected_streak=0,elapsed_seconds=0.))
        history=z.get('history',[]);evaluations=z.get('evaluations',[])
        episodes=z.get('episodes',512);next_quick=z.get('next_quick',0.);next_major=z.get('next_major',10800.)
        run_started=time.perf_counter();prior_elapsed=active['elapsed_seconds']
        train_search=BatchedSearch(d,t,net,batches=(16,32,64),adaptive=True)
        lr=recipe['selected']['lr'];loss=recipe['selected']['loss_kind']
        coefficients=torch.load('artifacts/pbs55_20261105/main/checkpoint.pt',map_location='cpu',weights_only=False)['calibration']['coefficients']
        config=dict(**vars(a),architecture='compact616_bounded_width512' if bounded else 'compact616_width512',loss=loss,lr=lr,hand_coverage_floor=.1,
            training='self-play only; frozen74k used only in evaluation',initialization='compact self-play value network; zero search regrets',
            ordinary_updates=1024,strong_updates=2048,later_ordinary_updates=1024,later_strong_updates=4096,
            evaluation_updates=1024,fit_updates=3000,fit_batch=1024,replay_rounds=8,exploration=.25,
            quick_eval='256/seat each45 training minutes',major_eval='1024/seat each3 training hours',
            final_eval='2048/seat',evaluation_fraction_target=.15,batches=[16,32,64],evaluation_batches=[8,8,8],
            collection_batching='power-of-two occupancy up to caps; evaluation retains fixed numerical batch',
            teacher='all legal actions; depth3 early/midgame, depth4 later, terminal with <=7 raises; bounded per round')
        atomic_json(out/'config.json',config)
        def elapsed():return prior_elapsed+time.perf_counter()-run_started
        def log(**kw):
            event={**active,**kw,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
            print(json.dumps(event),flush=True)
            with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
            atomic_json(out/'status.json',event)
        def publish():
            atomic_json(out/'summary.json',dict(training=history,evaluations=evaluations,active=active,config=config))
            atomic_json(out/'precision_queue.json',dict(kind='Self-play weighted learning: 12h research run',
                note=f'Search1024/2048, rising1024/4096 after3h; deeper teachers512 then1024. Hybrid evaluation only. '+
                f'Next quick at {next_quick/3600:.2f} training hours; major at {next_major/3600:.2f}h. '+
                f'{active["accepted_rounds"]} accepted fitting rounds; rejection streak {active["rejected_streak"]}. '+
                'Fixed1024-update evaluation policy; final2048 trajectories/seat. All intervals are sampling uncertainty, not exploitability.',jobs=[]))
        def persist():
            active['elapsed_seconds']=elapsed()
            save(source,dict(model=net.state_dict(),optimizer=opt.state_dict(),replay=replay,recipe=recipe,
                active=active,history=history,evaluations=evaluations,episodes=episodes,
                next_quick=next_quick,next_major=next_major,config=config))
            publish()
        def assess(games,label,updates=1024):
            if any(r['round']==active['round'] and r['label']==label for r in evaluations):
                return
            train_search.clear();gc.collect();torch.cuda.empty_cache()
            rng_cpu,rng_cuda=torch.get_rng_state(),torch.cuda.get_rng_state()
            search=BatchedSearch(d,t,net,batches=(8,8,8));opponent=Opponent55()
            started=time.perf_counter();scores=[[],[]];controls=[[],[]]
            folder=out/f'eval_r{active["round"]:04d}_{label}';folder.mkdir(exist_ok=True)
            log(kind='evaluation_start',label=label,games_per_seat=games,updates=updates)
            try:
                pool_size=512 if games>=1024 else 256
                for pool,begin in enumerate(range(0,games,pool_size)):
                    n=min(pool_size,games-begin);path=folder/f'pool_{pool:03d}.json'
                    if path.exists():r=json.loads(path.read_text())
                    else:
                        r=evaluate_claim_order(search,opponent,n,log,updates=updates,coefficients=coefficients,
                            seed=a.seed+10000019+active['round']*1009+pool*1000003+(31 if label=='long_search' else 0))
                        atomic_json(path,r)
                    for seat in (0,1):scores[seat]+=r['scores'][seat];controls[seat]+=r['controls'][seat]
                    search.clear()
                    log(kind='evaluation_pool',completed_per_seat=begin+n,total_per_seat=games,label=label)
                seats=[summarize_controlled(scores[s],controls[s],coefficients[s]) for s in (0,1)]
                deficit=100-sum(s['win_percent'] for s in seats);radius=196*math.sqrt(sum(s['standard_error']**2 for s in seats))
                result=dict(round=active['round'],training_seconds=active['training_seconds'],cumulative_targets=active['targets'],
                    label=label,opponent=opponent.tag,updates=updates,particles=1,seats=seats,gap_percent=deficit,
                    gap_ci95=[deficit-radius,deficit+radius],balanced_win_percent=50-deficit/2,
                    balanced_ci95=[50-(deficit+radius)/2,50-(deficit-radius)/2],
                    seconds=time.perf_counter()-started,metric='fixed opponent; not exploitability')
                evaluations.append(result);atomic_json(folder/'result.json',result)
            finally:
                search.clear();del search,opponent;gc.collect();torch.cuda.empty_cache()
                torch.set_rng_state(rng_cpu);torch.cuda.set_rng_state(rng_cuda)
            active['evaluation_seconds']+=time.perf_counter()-started
            log(kind='evaluation_complete',result=result);persist()
        log(kind='start',configuration=config);persist()
        while elapsed()<a.hours*3600:
            if (out/'PAUSE').exists():persist();log(kind='paused');return
            if shutil.disk_usage(out).free<10*2**30:persist();log(kind='disk_guard');return
            train_time=active['training_seconds']
            if train_time>=next_quick and (not evaluations or active['evaluation_seconds']<.22*max(train_time,1)):
                major=train_time>=next_major
                assess(1024 if major else 256,'precision' if major else 'quick')
                next_quick=active['training_seconds']+2700
                if major:
                    # A separate compute-scaling curve; never used to train an
                    # opponent-specific attacker or pick a loss function.
                    assess(256,'long_search',updates=2048)
                    next_major=active['training_seconds']+10800
                persist();continue
            active['round']+=1;torch.manual_seed(a.seed+1009*active['round'])
            updates=1024;strong=2048 if train_time<10800 else 4096
            started=time.perf_counter();train_search.clear()
            log(kind='collection_start',episodes=episodes,updates=updates,strong_updates=strong)
            fresh,col=collect(train_search,episodes,updates,log,strong_updates=strong,strong_phase=active['round']%4);train_search.clear()
            # Deeper labels get a measurable bounded share, independent of the
            # frozen opponent. Extra teacher work is triggered by learning stalls.
            stronger_teachers=train_time>=10800 or active['rejected_streak']>=2
            budget=min(210. if stronger_teachers else 150.,max(35.,col['seconds']*(.3 if stronger_teachers else .2)))
            teacher=deepen_targets(net,train_search,fresh,log,max_roots=48 if active['rejected_streak']>=2 else 32,
                updates=1024 if stronger_teachers else 512,budget_seconds=budget)
            replay=(replay+[fresh])[-8:]
            fitted=fit_weighted(net,opt,replay,steps=4000 if active['rejected_streak']>=2 else 3000,
                lr=lr*(.5 if active['rejected_streak']>=2 else 1),loss_kind=loss,log=log)
            active['accepted_rounds']+=int(fitted['accepted'])
            active['rejected_streak']=0 if fitted['accepted'] else active['rejected_streak']+1
            active['training_seconds']+=time.perf_counter()-started;active['targets']+=col['targets']
            record=dict(round=active['round'],training_seconds=active['training_seconds'],cumulative_targets=active['targets'],
                collection=col,teacher=teacher,fit=fitted,accepted_rounds=active['accepted_rounds'])
            history.append(record)
            save(out/f'round{active["round"]:04d}.pt',dict(model=net.state_dict(),round=active['round'],architecture='compact616_bounded' if bounded else 'compact616',
                width=512,updates=1024,batches=[8,8,8],spec_hands=246))
            save(out/f'targets{active["round"]:04d}.pt',fresh)
            # Aim for ~8 minutes of collection, with bounded changes between rounds.
            proposed=64*max(4,round(episodes*480/max(col['seconds'],1)/64))
            episodes=max(256,min(2048,max(episodes//2,min(episodes*2,proposed))))
            persist();log(kind='round_complete',**record,next_episodes=episodes)
        assess(2048,'final')
        persist();log(kind='completed_12h',note='All policies, replay and Adam state saved; VM remains running.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs55_weighted_overnight_20261107')
    p.add_argument('--hours',type=float,default=12);p.add_argument('--seed',type=int,default=571100)
    a=p.parse_args()
    try:main(a)
    except Exception:
        path=Path(a.out);path.mkdir(parents=True,exist_ok=True)
        atomic_json(path/'status.json',dict(kind='failed',error=traceback.format_exc(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        raise
