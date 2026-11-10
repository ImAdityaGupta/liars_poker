"""Resumable overnight depth-two PBS learning at69 claims, fixed-opponent evaluation."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,copy,json,sys,time,traceback,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs69_runtime import game69,new_model,EvaluationSearch,Opponent69
from scripts.pbs30_training import collect,fit
from scripts.pbs30_range_eval import evaluate_ranges
from scripts.run_pbs30 import atomic_json,save
from scripts.pbs69_eval_budget import plan_evaluation,final_count,reserve_final,midpoint_plan,continuous_plan

def main(a):
    import fcntl
    if a.continuous and not a.precision_eval:raise ValueError('--continuous requires --precision-eval')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        torch.set_num_threads(1);torch.manual_seed(a.seed)
        torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
        tuning=json.loads((out.parent/'tuning.json').read_text());assert tuning['passed']
        chosen=tuning['selected'];d,t,c=game69('cuda');net=new_model(d,t,c);net.chunk=chosen['inference_chunk']
        optimizer=torch.optim.Adam(net.parameters(),lr=.00015)
        search=EvaluationSearch(d,t,net,canonical_batch=chosen['batch'])
        active=dict(round=0,training_seconds=0.,evaluation_seconds=0.,targets=0)
        history=[];evaluations=[];replay=[];next_b=1800.;middle_done=False
        checkpoint=out/'checkpoint.pt';deadline=time.time()+a.hours*3600
        first_eval_at=deadline-a.hours*1800
        episodes=tuning['episodes']
        if checkpoint.exists():
            state=torch.load(checkpoint,map_location='cpu',weights_only=False)
            net.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
            active=state['active'];history=state['history'];evaluations=state['evaluations'];replay=state['replay']
            next_b=state['next_b'];middle_done=state['middle_done'];deadline=state['deadline'];episodes=state['episodes']
            first_eval_at=state.get('first_eval_at',deadline-a.hours*1800 if deadline is not None else time.time())
            middle_done=middle_done or any(e.get('label')=='B_precision_midpoint' for e in evaluations)
            torch.set_rng_state(state['rng_cpu']);torch.cuda.set_rng_state(state['rng_cuda'])
        if a.continuous:deadline=None
        calibration=None
        if a.precision_eval:
            calibration=json.loads((out.parent/'eval_optimization/pool_confirmation.json').read_text())
            assert calibration['confirmation'] and calibration['result']['complete']
            assert calibration['result']['scheduler']=='ascending latest claim across turns and seats'
            variances=[1.15*s['variance'] for s in calibration['controlled']]
            eval_rate=calibration['result']['seconds']/calibration['result']['games_per_seat']
            next_b=max(next_b,7200.)
        config=dict(**vars(a),tuning=chosen,initial_episodes=tuning['episodes'],deadline=deadline,
                    updates=512,fit_steps=2000,fit_batch=1024,lr=.00015,replay_rounds=4,
                    exploration=.25,initialization='zero output; no blueprint continuation',
                    evaluation='exact private-hand integration; independent public trajectories; fixed opponents only')
        atomic_json(out/'config.json',config)
        def publish_continuous_queue():
            p=continuous_plan(active['training_seconds'],active['evaluation_seconds'],evaluations,
                              eval_rate,time.time(),first_eval_at)
            atomic_json(out/'precision_queue.json',dict(kind='Continuous training and evaluation; no deadline',
                note='Next: '+p['opponent']+', '+str(p['games_per_seat'])+' trajectories per seat. '+
                'Keep the first B check after'+time.strftime('%H:%M UTC',time.gmtime(first_eval_at))+'. '+
                'Then rotate J / best / B, at least2 measured training hours between checks, '+
                'waiting longer if needed to keep evaluation near20% of compute. '+
                'Later checks use1,280 trajectories/seat; actual CIs shown. No automatic time limit.',
                plan=p,jobs=[]))
        if a.continuous:publish_continuous_queue()
        else:atomic_json(out/'precision_queue.json',dict(kind='Ten-hour training and evaluation window',
            note='Depth 2; 512 CFR+ updates; 2,000 fitting steps/round; persistent Adam. '+
                 ('Precision mode: completed fixed-count pools, independent action controls; up to20% of measured compute. '
                  'Exactly one midpoint B check:1,024 trajectories/seat at the first completed round after '+
                  time.strftime('%H:%M UTC',time.gmtime(deadline-a.hours*1800))+
                  ', once compute credit permits. Then final B/J/best, with counts chosen from remaining budget. '
                  'Midpoint expected CI half-width around1.1pp; final aim1pp, actual intervals reported. '
                  if a.precision_eval else 'Periodic B; midpoint J and best; final B/J/best; wall-time caps. ')+
                 'Best = mu11+S1 as P1, rho07 extended5k+S2 as P2. Scores are head-to-head, not exploitability.',jobs=[]))
        def log(**kw):
            event={**active,**kw,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
            print(json.dumps(event),flush=True)
            with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
            atomic_json(out/'status.json',event)
        def persist():
            save(checkpoint,dict(model=net.state_dict(),optimizer=optimizer.state_dict(),active=active,
                    history=history,evaluations=evaluations,replay=replay,next_b=next_b,
                    middle_done=middle_done,deadline=deadline,first_eval_at=first_eval_at,episodes=episodes,
                    rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state()))
            atomic_json(out/'summary.json',dict(training=history,evaluations=evaluations,active=active))
            if a.continuous:publish_continuous_queue()
        opponents={}
        def assess_precision(tags,games,label):
            from scripts.pbs69_fast_eval import DispatchSearch
            from scripts.pbs69_precision_eval import evaluate_precision
            search.clear()
            for tag in tags:
                if tag not in opponents:opponents[tag]=Opponent69(tag)
            cpu,cuda=torch.get_rng_state(),torch.cuda.get_rng_state()
            fast=DispatchSearch(d,t,net,canonical_batch=chosen['batch'],adaptive=False)
            log(kind='evaluation_start',opponents=tags,label=label,requested_per_seat=games,
                target_half_width_pp=1.,protocol='fixed count; no mid-pool timeout')
            started=time.perf_counter()
            try:
                result=evaluate_precision(fast,[opponents[tag] for tag in tags],games,
                    [calibration['coefficients'] for tag in tags],log,
                    seed=a.seed+90001+1009*active['round'],
                    output=out/f'precision_{active["round"]:04d}_{label}')
            finally:
                fast.clear();torch.set_rng_state(cpu);torch.cuda.set_rng_state(cuda)
            active['evaluation_seconds']+=time.perf_counter()-started
            for r in result['comparisons']:
                record={**r,'round':active['round'],'training_seconds':active['training_seconds'],
                    'label':r['opponent']+'_'+label,'requested_games_per_seat':games,
                    'precision_target_met':all(s['standard_error']*196<=1 for s in r['seats']),
                    'pooled_job_seconds':result['seconds']}
                evaluations.append(record);atomic_json(out/f'evaluation_{len(evaluations):03d}.json',record)
                log(kind='evaluation_complete',**record)
            search.clear();persist()
        def assess(tag,games,seconds,label):
            if seconds<30:return
            search.clear()
            if tag not in opponents:opponents[tag]=Opponent69(tag)
            # Evaluation RNG and graph warmup must not change subsequent training.
            cpu,cuda=torch.get_rng_state(),torch.cuda.get_rng_state()
            log(kind='evaluation_start',opponent=tag,label=label,requested_per_seat=games,budget_seconds=seconds)
            started=time.perf_counter()
            try:
                result=evaluate_ranges(search,512,1,games,seconds,log,
                    seed=a.seed+90001+1009*active['round']+{'B':0,'J':11,'best':23}[tag],
                    batch=a.eval_batch,opponent=tag,fixed_opponent=opponents[tag])
            finally:
                torch.set_rng_state(cpu);torch.cuda.set_rng_state(cuda)
            active['evaluation_seconds']+=time.perf_counter()-started
            record={**result,'round':active['round'],'training_seconds':active['training_seconds'],
                    'label':label,'requested_games_per_seat':games,
                    'metric':'fixed-opponent head-to-head; NOT exploitability'}
            evaluations.append(record);atomic_json(out/f'evaluation_{len(evaluations):03d}.json',record)
            log(kind='evaluation_complete',**record);search.clear();persist()
        log(kind='start',configuration=config)
        if not checkpoint.exists():persist()
        # Reserve compute for complete fixed-count evaluations; unused midpoint
        # allowance remains available to the final comparisons.
        evaluation_budget=a.hours*3600*.2
        final_reserve=evaluation_budget*(.75 if a.precision_eval else .5)
        def reservation():
            if not a.precision_eval:return final_reserve
            p=plan_evaluation(active['training_seconds'],active['evaluation_seconds'],
                variances,eval_rate,total_hours=a.hours,final=True)
            return reserve_final(active['training_seconds'],active['evaluation_seconds'],
                max(0,deadline-time.time()),p['estimated_seconds']*3,evaluation_budget)
        while a.continuous or time.time()<deadline-reservation():
            if (out/'PAUSE').exists():log(kind='paused');persist();return
            if shutil.disk_usage(out).free<10*2**30:log(kind='disk_guard');persist();return
            active['round']+=1;torch.manual_seed(a.seed+1009*active['round'])
            search.clear();started=time.perf_counter();log(kind='collection_start',episodes=episodes)
            data,collected=collect(search,episodes,512,log);search.clear()
            replay=(replay+[data])[-4:]
            fitted=fit(net,optimizer,replay,2000,1024,.00015,log)
            elapsed=time.perf_counter()-started
            active['training_seconds']+=elapsed;active['targets']+=collected['targets']
            record=dict(round=active['round'],training_seconds=active['training_seconds'],
                        cumulative_targets=active['targets'],collection=collected,fit=fitted)
            history.append(record)
            save(out/f'round{active["round"]:04d}.pt',dict(model=net.state_dict(),width=512,round=active['round'],tuning=chosen))
            save(out/f'targets{active["round"]:04d}.pt',data)
            # Budget-only adaptation at round boundaries; same search/learning.
            proposed=max(128,min(4096,128*max(1,round(episodes*900/max(elapsed,1)/128))))
            episodes=max(max(128,episodes//2),min(episodes*2,proposed))
            persist();log(kind='round_complete',**record,next_episodes=episodes)
            if a.continuous:
                plan=continuous_plan(active['training_seconds'],active['evaluation_seconds'],evaluations,
                    eval_rate,time.time(),first_eval_at)
                if plan['ready']:assess_precision([plan['opponent']],plan['games_per_seat'],'precision_rolling')
                else:log(kind='evaluation_budget',**plan)
                continue
            if a.precision_eval:
                plan=midpoint_plan(active['training_seconds'],active['evaluation_seconds'],
                    eval_rate,time.time(),deadline,middle_done,total_hours=a.hours)
                if plan['ready'] and time.time()+plan['estimated_seconds']<deadline-reservation():
                    assess_precision(['B'],plan['games_per_seat'],'precision_midpoint')
                    middle_done=True;persist()
                else:log(kind='evaluation_budget',**plan)
                continue
            available=evaluation_budget-final_reserve-active['evaluation_seconds']
            if active['training_seconds']>=next_b and available>120:
                assess('B',4096,min(600,available), 'B_progress')
                next_b=active['training_seconds']+3600;persist()
            if not middle_done and time.time()>deadline-a.hours*1800:
                available=evaluation_budget-final_reserve-active['evaluation_seconds']
                for tag in ('J','best'):
                    assess(tag,16384,min(600,max(0,available/2)),tag+'_middle')
                middle_done=True;persist()
        if a.precision_eval:
            plan=plan_evaluation(active['training_seconds'],active['evaluation_seconds'],
                variances,eval_rate,total_hours=a.hours,final=True)
            available=min(plan['available_seconds'],max(0,deadline-time.time()))
            games=final_count(plan['games_per_seat'],available,eval_rate,3)
            if games:assess_precision(['B','J','best'],games,'precision_final')
            else:log(kind='final_evaluation_deferred',reason='insufficient compute credit or wall time for a complete pool',available_seconds=available)
            log(kind='complete',rounds=active['round']);persist();return
        # Legacy protocol, retained only for reproducibility.
        for i,tag in enumerate(('B','J','best')):
            remaining=max(0,deadline-time.time())
            assess(tag,32768,min(1200,remaining/(3-i)),tag+'_final')
        log(kind='complete',rounds=active['round']);persist()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs69_20261105/main')
    p.add_argument('--hours',type=float,default=10);p.add_argument('--seed',type=int,default=20261105)
    p.add_argument('--eval-batch',type=int,default=256)
    p.add_argument('--precision-eval',action='store_true')
    p.add_argument('--continuous',action='store_true',help='Train and rotate precision evaluations without a time deadline')
    a=p.parse_args()
    try:main(a)
    except Exception:
        Path(a.out).mkdir(parents=True,exist_ok=True)
        atomic_json(Path(a.out)/'status.json',dict(kind='failed',error=traceback.format_exc(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        raise
