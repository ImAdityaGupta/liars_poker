"""Pause-safe extension of the last seven published 3v2 evaluations to 4M/seat."""
import fcntl,json,os,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from liars_poker.eval.neural_snapshot_queue import atomic_json,snapshot_jobs,read_scores,evaluate_snapshot,score_block,fingerprint

ROOT=Path('artifacts/showdown_rank6_rotation_20261028')
RUN=ROOT/'3v2';OUT=ROOT/'precision_3v2';TARGET=4194304

def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(1)
    state=dict(status='waiting_for_checkpoint',pid=os.getpid(),started=time.time(),target_games=TARGET)
    atomic_json(OUT/'status.json',state)
    assert (ROOT/'PAUSE').exists(),'Training pause must be requested first'
    with (ROOT/'owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert json.loads((ROOT/'rotation.json').read_text())['stage']=='paused'
        if (OUT/'plan.json').exists():jobs=json.loads((OUT/'plan.json').read_text())['jobs']
        else:
            jobs=snapshot_jobs(RUN)[:7]
            assert len(jobs)==7
            atomic_json(OUT/'plan.json',dict(jobs=jobs,target_games=TARGET,seed=20261028,
                note='Extend existing counter streams to 4x total samples; preserve training pause.'))
        before={str(j['iteration']):json.loads((RUN/'sampled_evaluation'/j['snapshot']/'summary.json').read_text())
                for j in jobs if (RUN/'sampled_evaluation'/j['snapshot']/'summary.json').exists()}
        if not (OUT/'before.json').exists():atomic_json(OUT/'before.json',before)
        try:
            state.update(status='tuning',iterations=[j['iteration'] for j in jobs]);atomic_json(OUT/'status.json',state)
            j=jobs[0];sha=fingerprint(Path(j['policy']));sweep=[]
            for batch in (8192,32768,65536):
                torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                t=time.perf_counter()
                try:
                    score_block(j['policy'],sha,'cuda',1,917,0,65536,'tensor',batch,65536)
                    torch.cuda.synchronize()
                    sweep.append(dict(batch=batch,seconds=time.perf_counter()-t,peak_gib=torch.cuda.max_memory_allocated()/2**30))
                except torch.cuda.OutOfMemoryError:sweep.append(dict(batch=batch,status='oom'))
            best=min((r for r in sweep if 'seconds' in r),key=lambda r:r['seconds'])['batch']
            atomic_json(OUT/'tuning.json',dict(sweep=sweep,selected=best,inference_rows=65536))
            for i,j in enumerate(jobs):
                output=RUN/'sampled_evaluation'/j['snapshot'];done=len(read_scores(output))
                while done<TARGET:
                    state.update(status='evaluating',index=i,total=len(jobs),iteration=j['iteration'],games=done,
                                 batch=best,updated=time.time());atomic_json(OUT/'status.json',state)
                    atomic_json(RUN/'sampled_evaluation/queue.json',dict(status='evaluating',iteration=j['iteration'],
                        games_per_seat=done,target_games=TARGET,precision_job=i+1,precision_jobs=len(jobs),updated_unix=time.time()))
                    summary=evaluate_snapshot(j,output,seed=20261028,depth=1,games=min(262144,TARGET-done),
                        device='cuda',backend='tensor',trajectory_batch_size=best,inference_rows=65536)
                    done=summary['games_per_seat']
                    print(json.dumps(dict(iteration=j['iteration'],games=done,gap=summary['exploitability_estimate'])),flush=True)
            summaries=[json.loads((RUN/'sampled_evaluation'/j['snapshot']/'summary.json').read_text()) for j in jobs]
            # Two columns contain attacker scores; their sum minus one is the gap.
            latest=read_scores(RUN/'sampled_evaluation'/jobs[0]['snapshot']).sum(1)-1
            comparisons=[]
            for j in jobs[1:]:
                previous=read_scores(RUN/'sampled_evaluation'/j['snapshot']).sum(1)-1
                delta=latest-previous;m=float(delta.mean());h=float(1.96*delta.std(ddof=1)/np.sqrt(len(delta)))
                comparisons.append(dict(latest=jobs[0]['iteration'],earlier=j['iteration'],gap_change=m,ci95=[m-h,m+h]))
            atomic_json(OUT/'results.json',dict(summaries=summaries,paired_gap_changes=comparisons,games_per_seat=TARGET))
            state.update(status='complete',updated=time.time(),games=TARGET);atomic_json(OUT/'status.json',state)
            atomic_json(RUN/'sampled_evaluation/queue.json',dict(status='complete',games_per_seat=TARGET,
                precision_iterations=[j['iteration'] for j in jobs],updated_unix=time.time()))
        except BaseException as e:
            state.update(status='failed',error=repr(e),updated=time.time());atomic_json(OUT/'status.json',state);raise

if __name__=='__main__':main()
