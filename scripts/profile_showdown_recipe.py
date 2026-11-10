"""Read-only production-log summary and disposable-checkpoint CUDA timing."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.source=a.source.resolve();a.output=a.output.resolve()
    a.output.mkdir(parents=True,exist_ok=True)
    training=lines(a.source/'training.jsonl')
    q=lines(a.source/'q_fit.jsonl');snapshots=lines(a.source/'snapshots.jsonl')
    result={'production':{}}
    for label,rows in [('first_500',[r for r in training if r['iteration']<=500]),('recent_100',training[-100:])]:
        lo,hi=rows[0]['iteration'],rows[-1]['iteration']
        totals=dict(updates=len(rows),first=lo,last=hi,iteration_s=sum(r['iteration_s'] for r in rows))
        for key in ('traversal_s_by_player','regret_training_s_by_player','strategy_training_s_by_player'):
            totals[key]=sum(sum(r[key]) for r in rows)
        totals['q_fit_s']=sum(r['fit_s'] for r in q if lo<=r['iteration']<=hi)
        totals['snapshots']=[r for r in snapshots if lo<=r['iteration']<=hi]
        result['production'][label]=totals
    import torch
    from scripts.run_cfr_plus_69_sparse_adaptive import load_run
    torch.set_num_threads(2)
    manifest=json.loads((a.source/'manifest.json').read_text())
    scratch=a.output/'scratch';scratch.mkdir(exist_ok=True)
    (scratch/'manifest.json').write_text(json.dumps(manifest))
    link=scratch/'latest_checkpoint.pt.zst'
    if not link.exists():link.symlink_to(a.source/'latest_checkpoint.pt.zst')
    start=time.perf_counter()
    trainer,progress,replay,fitter,controller=load_run(scratch,manifest['settings'])
    result['checkpoint_load_s']=time.perf_counter()-start
    config=manifest['settings']
    trainer.action_value_record_reference_batch=config['traversal_batch_size']
    trainer.traversal_inference_rows=65536
    counts=training[-1]['roots_by_player'];batch=training[-1]['traversal_batch_size']
    state={'inside':False,'enabled':False};events=defaultdict(list);stacks=defaultdict(list)
    def install(model,name):
        def before(_model,_args):
            if state['inside'] and state['enabled']:
                event=torch.cuda.Event(enable_timing=True);event.record();stacks[name].append(event)
        def after(_model,_args,_output):
            if state['inside'] and state['enabled']:
                end=torch.cuda.Event(enable_timing=True);end.record();events[name].append((stacks[name].pop(),end))
        model.register_forward_pre_hook(before);model.register_forward_hook(after)
    # The first disposable update initializes the traversal object and its Q model.
    def update():
        trainer._action_value_records=[];trainer.regret_fit_learning_rate=None
        return trainer.run_iteration(traversals_per_player=tuple(counts),traversal_batch_sizes=(batch,batch),
                                     q_record_baseline=(config['q_record_limit_per_layer'],config['traversal_batch_size']))
    update()
    traverser=trainer._gpu_traverser
    original=traverser.run_traversals
    def wrapped(*args,**kwargs):
        state['inside']=True
        try:return original(*args,**kwargs)
        finally:state['inside']=False
    traverser.run_traversals=wrapped
    for i,model in enumerate(trainer.regret_nets):install(model,f'regret_p{i+1}')
    if traverser.action_value_model is not None:install(traverser.action_value_model,'Q')
    records=[]
    for index in range(12):
        state['enabled']=index%2==1;events.clear()
        torch.cuda.synchronize();start=time.perf_counter();row=update();torch.cuda.synchronize()
        record=dict(index=index,profiled=state['enabled'],wall_s=time.perf_counter()-start,
                    traversal_s=sum(row['traversal_s_by_player']),regret_fit_s=sum(row['regret_training_s_by_player']),
                    average_fit_s=sum(row['strategy_training_s_by_player']),edges=sum(row['sampled_claim_edges_by_player']),
                    neural_s={name:sum(s.elapsed_time(e) for s,e in pairs)/1000 for name,pairs in events.items()},
                    forward_calls={name:len(pairs) for name,pairs in events.items()})
        records.append(record)
    profiled=[r for r in records if r['profiled']]
    result['profile']=dict(source_iteration=progress['iteration'],roots=counts,batch=batch,inference_rows=65536,
        records=records,mean_traversal_s=statistics.mean(r['traversal_s'] for r in profiled),
        mean_neural_s={name:statistics.mean(r['neural_s'].get(name,0) for r in profiled) for name in events},
        mean_profiled_wall_s=statistics.mean(r['wall_s'] for r in profiled),
        mean_unprofiled_wall_s=statistics.mean(r['wall_s'] for r in records if not r['profiled']))
    (a.output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
