"""Bounded precision queue; takes the PBS owner lock after the active evaluator.

Never resumes training. Completed jobs are skipped on restart; partial batch
counts and CIs are saved independently and are not mislabeled completed jobs.
"""
import os,sys,json,time,argparse,fcntl,traceback
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs30_runtime import game30,new_model,Search
from scripts.pbs30_batched_eval import evaluate_batched,EvaluationSearch
from scripts.pbs30_range_eval import evaluate_ranges
from scripts.run_pbs30 import atomic_json

REFERENCE='path:artifacts/cfr_plus_30_5090/cfr30_5090_lr1e4_fork_0210_20261006/1110m/average_policy'


def plan():
    # Full game count, independent live defender seeds in both seats.
    return [dict(round=61,label='precision_d1_8192',opponent='d1',games=8192,
                 seconds=7200,particles=128,batch=256)]+[
        dict(round=r,label='precision_historical',opponent=REFERENCE,games=n,
             seconds=cap,particles=1,batch=None)
        for r,n,cap in ((61,65536,9000),(1,8192,1800),(13,8192,1800),
                        (24,8192,1800),(42,8192,1800))]


def main(a):
    out=Path(a.out);jobs=plan()
    queue=dict(kind='waiting_for_active_evaluation',jobs=jobs,
               note='Current evaluation finishes first. No new training.')
    atomic_json(out/'precision_queue.json',queue)
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        print('Waiting for active evaluation owner lock',flush=True)
        fcntl.flock(lock,fcntl.LOCK_EX)
        range_summary=out/'range_eval/summary.json'
        if range_summary.exists() and not (out/'RANGE_SCORING_VALIDATED.json').exists():
            if json.loads(range_summary.read_text()).get('kind')=='complete':
                from scripts.validate_pbs30_range_benchmark import main as validate_ranges
                try:validate_ranges(out)
                except Exception as error:print('Range validation failed; retaining binary scoring:',error,flush=True)
        base=json.loads((out/'summary.json').read_text());active=base['active'];context={}
        def log(**kw):
            event={**active,**context,**kw,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
            print(json.dumps(event),flush=True)
            with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
            atomic_json(out/'status.json',event)
            if kw.get('kind') in ('evaluation_progress','range_evaluation_progress'):
                path=out/f"partial_{context['round']:04d}_{context['label']}.json"
                partial=json.loads(path.read_text()) if path.exists() else {}
                partial[str(kw['defender'])]=event;atomic_json(path,partial)
        torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.manual_seed(192)
        d,t,c=game30('cuda');net=new_model(d,t,c);net.chunk=65536
        search=EvaluationSearch(d,t,net,leaf_budget=262144)
        loaded=None
        def load(r):
            nonlocal loaded
            if loaded!=r:
                search.clear()
                net.load_state_dict(torch.load(out/f'round{r:04d}.pt',map_location='cuda',weights_only=False)['model'])
                loaded=r
        load(61)
        tuning=out/'precision_batch_tuning.json'
        if tuning.exists():best=json.loads(tuning.read_text())['selected']
        else:
            records=[]
            context.update(round=61,label='precision_high_batch_sweep')
            # Do not stop at 1,024 merely because it was the previous maximum.
            for batch in (1024,2048,4096):
                search.clear();log(kind='evaluation_tuning',batch=batch)
                result=evaluate_batched(search,512,1,batch,900,log,seed=710411,batch=batch,opponent=REFERENCE)
                n=sum(s['games'] for s in result['seats'] if s)
                records.append(dict(batch=batch,games=n,seconds=result['seconds'],
                                    complete=n==2*batch,games_per_second=n/result['seconds']))
                atomic_json(out/'precision_batch_tuning_progress.json',records)
            eligible=[r for r in records if r['complete']]
            if not eligible:raise RuntimeError('No high-batch trial completed both seats')
            best=max(eligible,key=lambda r:r['games_per_second'])['batch']
            atomic_json(tuning,dict(records=records,selected=best))
            log(kind='evaluation_tuning_complete',records=records,selected=best)
        for index,job in enumerate(jobs):
            if any(e['label']==job['label'] and e['round']==job['round'] for e in base['evaluations']):continue
            if (out/'PAUSE_PRECISION').exists():
                queue.update(kind='paused',next_job=index);atomic_json(out/'precision_queue.json',queue);return
            load(job['round']);search.clear()
            training=next(r for r in base['training'] if r['round']==job['round'])
            context.update(round=job['round'],training_seconds=training['training_seconds'],label=job['label'])
            queue.update(kind='running',current_job=index,selected_fixed_batch=best)
            atomic_json(out/'precision_queue.json',queue)
            batch=job['batch'] or best
            use_ranges=job['opponent']!='d1' and (out/'RANGE_SCORING_VALIDATED.json').exists()
            if use_ranges:
                batch=json.loads((out/'RANGE_SCORING_VALIDATED.json').read_text())['selected_batch']
            log(kind='evaluation_start',games_per_seat=job['games'],batch=batch,particles=job['particles'],
                scoring='joint-hand-range' if use_ranges else 'binary-dealt-game')
            evaluator=evaluate_ranges if use_ranges else evaluate_batched
            result=evaluator(search,512,job['particles'],job['games'],job['seconds'],log,
                                    seed=710411+1009*job['round']+index,batch=batch,opponent=job['opponent'])
            record=dict(**context,**result,requested_games_per_seat=job['games'])
            record['complete']=all(s and s['games']==job['games'] for s in result['seats'])
            base['evaluations'].append(record)
            atomic_json(out/f"evaluation_{len(base['evaluations']):03d}.json",record)
            atomic_json(out/'summary.json',base);log(kind='evaluation_complete',**record)
        queue.update(kind='complete');atomic_json(out/'precision_queue.json',queue)
        log(kind='precision_queue_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs30_20261104/main');a=p.parse_args()
    try:main(a)
    except Exception:
        atomic_json(Path(a.out)/'status.json',dict(kind='precision_queue_failed',error=traceback.format_exc()))
        raise
