"""Paired, frozen-policy regret inference sweep; production checkpoint untouched."""
import argparse
import json
from pathlib import Path
import random
import statistics
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--repetitions',type=int,default=8)
    p.add_argument('--batch',type=int);a=p.parse_args()
    a.source=a.source.resolve();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
    import torch
    from scripts.run_cfr_plus_69_sparse_adaptive import load_run
    from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser,action_value_limit_for_batch
    torch.set_num_threads(2)
    manifest=json.loads((a.source/'manifest.json').read_text());config=manifest['settings']
    scratch=a.output/'scratch';scratch.mkdir(exist_ok=True)
    (scratch/'manifest.json').write_text(json.dumps(manifest))
    link=scratch/'latest_checkpoint.pt.zst'
    if not link.exists():link.symlink_to(a.source/'latest_checkpoint.pt.zst')
    trainer,progress,replay,fitter,controller=load_run(scratch,config)
    latest=json.loads((a.source/'training.jsonl').read_text().splitlines()[-1])
    roots=latest['roots_by_player'];batch=a.batch or latest['traversal_batch_size']
    trainer.action_value_record_reference_batch=config['traversal_batch_size']
    traverser=GPUDeepCFRPlusTraverser(trainer)
    reservoir_state=[(b.size,b.seen) for b in trainer.strategy_buffers]
    events=[];stack=[];sizes=[]
    def before(model,args):
        sizes.append(len(args[0]));event=torch.cuda.Event(enable_timing=True);event.record();stack.append(event)
    def after(model,args,out):
        end=torch.cuda.Event(enable_timing=True);end.record();events.append((stack.pop(),end))
    for model in trainer.regret_nets:
        model.register_forward_pre_hook(before);model.register_forward_hook(after)
    def trial(limit,seed):
        trainer.traversal_inference_rows=limit
        torch.manual_seed(seed)
        for b in trainer.regret_buffers+trainer.regret_validation_buffers:b.clear()
        for b,(size,seen) in zip(trainer.strategy_buffers,reservoir_state):
            b.size=size;b.seen=seen
        trainer._action_value_records=[]
        events.clear();stack.clear();sizes.clear()
        traverser.clear_call_averaging_cache()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();edges=0
        for seat,count in enumerate(roots):
            traverser.clear_call_averaging_cache()
            remaining=count
            while remaining:
                n=min(batch,remaining)
                trainer.action_value_record_limit_per_layer=action_value_limit_for_batch(
                    config['q_record_limit_per_layer'],config['traversal_batch_size'],count,n,
                    trainer.action_value_record_reference_batch)
                row=traverser.run_traversals(seat,n)
                edges+=row['sampled_claim_edges'];remaining-=n
        torch.cuda.synchronize()
        return dict(limit=limit,seed=seed,traversal_s=time.perf_counter()-start,edges=edges,
                    regret_inference_s=sum(s.elapsed_time(e) for s,e in events)/1000,
                    peak_GiB=torch.cuda.max_memory_allocated()/2**30,max_forward_rows=max(sizes,default=0),calls=len(sizes))
    candidates=[8192,16384,32768,65536,131072,262144,524288]
    valid=[];failures=[];records=[]
    for limit in candidates:
        try:
            row=trial(limit,731);valid.append(limit);print('warm '+json.dumps(row),flush=True)
            if row['max_forward_rows']<limit:break
        except torch.cuda.OutOfMemoryError:
            failures.append(limit);stack.clear();events.clear();trainer._action_value_records=[]
            torch.cuda.empty_cache();break
    for repetition in range(a.repetitions):
        order=list(valid);random.Random(100+repetition).shuffle(order)
        for limit in order:
            records.append(trial(limit,8100+repetition))
    summaries=[]
    for limit in valid:
        rows=[r for r in records if r['limit']==limit]
        summaries.append(dict(limit=limit,median_s=statistics.median(r['traversal_s'] for r in rows),
            mean_s=statistics.mean(r['traversal_s'] for r in rows),
            regret_inference_s=statistics.mean(r['regret_inference_s'] for r in rows),
            peak_GiB=max(r['peak_GiB'] for r in rows),max_forward_rows=max(r['max_forward_rows'] for r in rows),
            mean_edges=statistics.mean(r['edges'] for r in rows)))
    best=min(summaries,key=lambda r:r['mean_s'])
    chosen=min((r for r in summaries if r['mean_s']<=1.02*best['mean_s']),key=lambda r:r['limit'])
    result=dict(source=str(a.source),iteration=progress['iteration'],roots=roots,batch=batch,
                selected=chosen['limit'],oom_candidates=failures,summaries=summaries,records=records)
    (a.output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2),flush=True)

if __name__=='__main__':main()
