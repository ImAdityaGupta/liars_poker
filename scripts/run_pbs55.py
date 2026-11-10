"""Continuous 5v5 PBS research; first 12h is a review window, not a stop time."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,json,time,math,gc,shutil,traceback,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55,new_model,TrainingSearch,Opponent55
from scripts.pbs_claim_order_collection import collect
from scripts.pbs30_training import fit
from scripts.pbs69_fast_eval import DispatchSearch
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs69_precision_eval import evaluate_precision
from scripts.pbs_match_controls import fit_coefficients
from scripts.run_pbs30 import atomic_json,save

def main(a):
    import fcntl
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        torch.set_num_threads(1);torch.manual_seed(a.seed)
        torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
        tuning=json.loads((out.parent/'tuning.json').read_text());assert tuning['passed']
        chosen=tuning['selected'];d,t,c=game55('cuda');net=new_model(d,t,c);net.chunk=chosen['inference_chunk']
        optimizer=torch.optim.Adam(net.parameters(),lr=.00015)
        search=TrainingSearch(d,t,net,canonical_batch=chosen['batch'])
        active=dict(round=0,training_seconds=0.,evaluation_seconds=0.,targets=0)
        history=[];evaluations=[];replay=[];episodes=tuning['episodes'];calibration=None
        eval_estimate=1800.;next_eval_training=7200.;eval_count=1280;checkpoint=out/'checkpoint.pt'
        if checkpoint.exists():
            z=torch.load(checkpoint,map_location='cpu',weights_only=False)
            assert z['spec_hands']==246 and z['opponent']=='showdown_5v5_74000'
            net.load_state_dict(z['model']);optimizer.load_state_dict(z['optimizer'])
            active=z['active'];history=z['history'];evaluations=z['evaluations'];replay=z['replay']
            episodes=z['episodes'];calibration=z['calibration'];eval_estimate=z['eval_estimate']
            next_eval_training=z['next_eval_training'];eval_count=z['eval_count']
            torch.set_rng_state(z['rng_cpu']);torch.cuda.set_rng_state(z['rng_cuda'])
        config=dict(**vars(a),continuous=True,review_window_hours=12,deadline=None,
            spec_hands=246,claims=69,opponent='showdown_5v5_74000',tuning=chosen,
            search_depth=2,updates=512,fit_steps=2000,fit_batch=1024,lr=.00015,
            lr_schedule='cosine within fit; restore selected model and Adam',replay_rounds=4,
            exploration=.25,initialization='fresh zero-output value network',
            evaluation='fixed-opponent matches, NOT exploitability; independent trajectories and private-hand integration')
        atomic_json(out/'config.json',config)
        def log(**kw):
            event={**active,**kw,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
            print(json.dumps(event),flush=True)
            with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
            atomic_json(out/'status.json',event)
        def publish():
            atomic_json(out/'summary.json',dict(training=history,evaluations=evaluations,active=active))
            credit=active['training_seconds']/4-active['evaluation_seconds']
            atomic_json(out/'precision_queue.json',dict(kind='Continuous 5v5 research; first12h review window',
                note=f'Frozen showdown74k in BOTH seats. Next evaluation: {eval_count:,} trajectories/seat. '+
                     f'At least2 training hours between evaluations; earned20% compute budget. '+
                     f'Next training threshold {next_eval_training/3600:.2f}h; estimated evaluation {eval_estimate/60:.1f}min; '+
                     f'available credit {credit/60:.1f}min. No deadline.',jobs=[]))
        def persist():
            save(checkpoint,dict(model=net.state_dict(),optimizer=optimizer.state_dict(),spec_hands=246,
                opponent='showdown_5v5_74000',active=active,history=history,evaluations=evaluations,replay=replay,
                episodes=episodes,calibration=calibration,eval_estimate=eval_estimate,
                next_eval_training=next_eval_training,eval_count=eval_count,
                rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state()))
            publish()
        def assess():
            nonlocal calibration,eval_estimate,next_eval_training,eval_count
            search.clear();gc.collect();torch.cuda.empty_cache()
            cpu,cuda=torch.get_rng_state(),torch.cuda.get_rng_state()
            opponent=Opponent55();fast=DispatchSearch(d,t,net,canonical_batch=chosen['batch'])
            start=time.perf_counter();pilot_seconds=0.
            log(kind='evaluation_start',games_per_seat=eval_count,opponent=opponent.tag)
            try:
                if calibration is None:
                    pilot_path=out/'control_pilot.json'
                    if pilot_path.exists():calibration=json.loads(pilot_path.read_text())
                    else:
                        log(kind='independent_control_pilot',games_per_seat=128)
                        pilot=evaluate_claim_order(fast,opponent,128,log,seed=a.seed+7000001)
                        calibration=dict(coefficients=[fit_coefficients(pilot['scores'][s],pilot['controls'][s]) for s in (0,1)],
                            pilot=pilot,round=active['round'])
                        atomic_json(pilot_path,calibration);pilot_seconds=pilot['seconds'];fast.clear()
                result=evaluate_precision(fast,[opponent],eval_count,[calibration['coefficients']],log,
                    seed=a.seed+10000019+active['round']*1009,
                    output=out/f'eval_round{active["round"]:04d}',max_pool=256)
            finally:
                fast.clear();del fast,opponent;gc.collect();torch.cuda.empty_cache()
                torch.set_rng_state(cpu);torch.cuda.set_rng_state(cuda)
            active['evaluation_seconds']+=time.perf_counter()-start
            r=result['comparisons'][0]
            r.update(round=active['round'],training_seconds=active['training_seconds'],label='74k_precision',
                pooled_job_seconds=result['seconds'],pilot_seconds=pilot_seconds,
                precision_target_met=all(s['standard_error']*196<=1 for s in r['seats']))
            evaluations.append(r);atomic_json(out/f'evaluation_{len(evaluations):03d}.json',r)
            # Fixed counts selected using prior independent evaluation, never stop
            # the current pool based on its running score or CI.
            required=math.ceil(max(s['variance'] for s in r['seats'])*(1.96/.01)**2)
            next_count=max(1280,min(8192,256*math.ceil(required/256)))
            eval_estimate=result['seconds']*next_count/eval_count*1.15
            eval_count=next_count;next_eval_training=active['training_seconds']+7200
            persist();log(kind='evaluation_complete',**r)
        log(kind='start',configuration=config);persist()
        while True:
            if (out/'PAUSE').exists():persist();log(kind='paused');return
            if shutil.disk_usage(out).free<10*2**30:persist();log(kind='disk_guard');return
            credit=active['training_seconds']/4-active['evaluation_seconds']
            if active['training_seconds']>=next_eval_training and credit>=eval_estimate:
                assess();continue
            active['round']+=1;torch.manual_seed(a.seed+1009*active['round'])
            search.clear();started=time.perf_counter();log(kind='collection_start',episodes=episodes)
            data,col=collect(search,episodes,512,log);search.clear()
            replay=(replay+[data])[-4:]
            fitted=fit(net,optimizer,replay,2000,1024,.00015,log)
            elapsed=time.perf_counter()-started;active['training_seconds']+=elapsed;active['targets']+=col['targets']
            record=dict(round=active['round'],training_seconds=active['training_seconds'],
                cumulative_targets=active['targets'],collection=col,fit=fitted)
            history.append(record)
            save(out/f'round{active["round"]:04d}.pt',dict(model=net.state_dict(),width=512,round=active['round'],
                tuning=chosen,spec_hands=246,updates=512))
            save(out/f'targets{active["round"]:04d}.pt',data)
            proposed=max(128,min(4096,128*max(1,round(episodes*1200/max(elapsed,1)/128))))
            episodes=max(max(128,episodes//2),min(episodes*2,proposed))
            persist();log(kind='round_complete',**record,next_episodes=episodes)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs55_20261105/main');p.add_argument('--seed',type=int,default=550051)
    a=p.parse_args()
    try:main(a)
    except Exception:
        Path(a.out).mkdir(parents=True,exist_ok=True)
        atomic_json(Path(a.out)/'status.json',dict(kind='failed',error=traceback.format_exc(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        raise
