"""Isolated batch sweep from one frozen checkpoint; never saves benchmark updates."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch',type=int)
    p.add_argument('--roots',type=int,default=11000)
    p.add_argument('--roots-p2',type=int)
    p.add_argument('--updates',type=int,default=23)
    p.add_argument('--inference-rows',type=int,default=65536)
    a=p.parse_args();a.source=a.source.resolve();a.output=a.output.resolve()
    roots=(a.roots,a.roots_p2 if a.roots_p2 is not None else a.roots)
    a.output.mkdir(parents=True,exist_ok=True)
    if a.batch is None:
        for batch in (512,1024,2048,4096,8192,16384,32768):
            logpath=a.output/f'worker_{batch}.log'
            with logpath.open('w') as log:
                result=subprocess.run([sys.executable,'-u',__file__,'--source',str(a.source),
                    '--output',str(a.output),'--batch',str(batch),'--roots',str(roots[0]),'--roots-p2',str(roots[1]),'--updates',str(a.updates),'--inference-rows',str(a.inference_rows)],
                    stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                (a.output/f'failure_{batch}.json').write_text(json.dumps(dict(batch=batch,code=result.returncode)))
                if 'torch.OutOfMemoryError:' in logpath.read_text() and list(a.output.glob('result_*.json')):
                    print(f'Batch {batch} exceeds VRAM; keep the successful smaller sweep results',flush=True)
                    break
                raise RuntimeError(f'Batch {batch} failed; inspect before continuing')
            print((a.output/f'result_{batch}.json').read_text().split('"records"')[0],flush=True)
            if batch>=max(roots):break  # Higher limits cannot create additional useful rows.
        return
    import torch
    from scripts.run_cfr_plus_69_sparse_adaptive import load_run
    torch.set_num_threads(2)
    scratch=a.output/f'batch_{a.batch}';scratch.mkdir(exist_ok=True)
    manifest=json.loads((a.source/'manifest.json').read_text())
    (scratch/'manifest.json').write_text(json.dumps(manifest))
    compressed=scratch/'latest_checkpoint.pt.zst'
    if not compressed.exists():compressed.symlink_to(a.source/'latest_checkpoint.pt.zst')
    trainer,progress,replay,fitter,controller=load_run(scratch,manifest['settings'])
    trainer.traversal_inference_rows = a.inference_rows
    trainer.action_value_record_reference_batch = manifest['settings']['traversal_batch_size']
    # Keep Q sample density fixed as the traversal batch grows, including tails.
    baseline=(manifest['settings']['q_record_limit_per_layer'],manifest['settings']['traversal_batch_size'])
    records=[]
    for i in range(a.updates):
        trainer._action_value_records=[]
        trainer.regret_fit_learning_rate=None
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        result=trainer.run_iteration(traversals_per_player=roots,
            traversal_batch_sizes=(a.batch,a.batch),q_record_baseline=baseline)
        torch.cuda.synchronize()
        replay.add(trainer._action_value_records,validation=trainer.iteration%10==0)
        trainer._action_value_records=None
        seconds=time.perf_counter()-start
        assert all(math.isfinite(v) for v in result['regret_loss']+result['strategy_loss'])
        peak=max(m['peak_bytes'] for seat in result['traversal_batch_metrics'] for m in seat)
        row=dict(batch=a.batch,actual_max_batch=min(max(roots),a.batch),index=i,
            seconds=seconds,edges=sum(result['sampled_claim_edges_by_player']),
            traversal_s=sum(result['traversal_s_by_player']),
            regret_fit_s=sum(result['regret_training_s_by_player']),
            average_fit_s=sum(result['strategy_training_s_by_player']),peak_GiB=peak/2**30)
        records.append(row)
        if i in (2,12,22):print(json.dumps(row),flush=True)
    measured=records[3:]
    summary=dict(batch=a.batch,actual_max_batch=min(max(roots),a.batch),
        source_iteration=progress['iteration'],roots_per_seat=roots,inference_rows=a.inference_rows,measured_updates=len(measured),
        median_s=statistics.median(r['seconds'] for r in measured),
        edges_per_s=sum(r['edges'] for r in measured)/sum(r['seconds'] for r in measured),
        mean_edges=statistics.mean(r['edges'] for r in measured),
        median_traversal_s=statistics.median(r['traversal_s'] for r in measured),
        peak_GiB=max(r['peak_GiB'] for r in records))
    (a.output/f'result_{a.batch}.json').write_text(json.dumps(dict(summary=summary,records=records),indent=2))
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
