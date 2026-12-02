"""Isolated warm start: retain source regrets and averages; replace only M.

The original source is read-only. Periodic policy-only exports are inexpensive;
the full source checkpoint remains available if the optional branch must replay.
"""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import argparse,json,time,copy
from pathlib import Path
import torch
from scripts.pbs_six_frontier_study import OUT,SOURCE,atomic,event,save
from scripts.pbs_direct_checkpoint import DirectCheckpoint,digest,numerical_layout
from scripts.export_six_frontier_policy import export

def setup(source,model):
    from scripts.pbs_streaming_opening import StreamingOpening
    from scripts.pbs_continuation_game_engine import ContinuationGameBank
    source=Path(source);meta=json.loads((source/'manifest.json').read_text())
    if meta['version']!=1:raise ValueError('Warm start requires a full resumable checkpoint')
    env=torch.load(source/meta['environment']['file'],map_location='cuda',weights_only=True)
    d,t=env['d'],env['truth'];experts=torch.load(model,map_location='cuda',weights_only=False)['experts']
    assert experts.shape==env['experts'].shape and bool(torch.isfinite(experts).all())
    net=ContinuationGameBank(d,t,experts);net.requires_grad_(False)
    torch.set_num_threads(8);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    execution=json.loads((source.parent.parent/'execution.json').read_text())
    kwargs={k:execution[k] for k in ('fast_storage','fast_children','fast_readonly','leaf_rows','raw_child_limit',
        'async_d2h','pinned_averages','fast_paths','child_pages','resident_averages','async_slots','fused_pack',
        'fused_normalize','fast_cf','global_children','stable_children','merge_children','paired_state','predecode','fast_calls')}
    x=d.new_full((1,len(d)),1/len(d));layout=meta['extra']['numerical_layout']
    stream=StreamingOpening(d,t,net,x,x,target_nodes=1200000,max_batch=64,max_host_gib=execution['host_gib'],
        precision=layout['precision'],algorithm=layout['algorithm'],host_mode='slab',prefetch=True,
        early_average=True,raw_children=layout['raw_children'],lazy_arena=True,progress=lambda **v:event(**v),**kwargs)
    stream.codec.pool.max_bytes=int(execution['pool_gib']*2**30);stream.average_max_gib=70
    stream.hand_counts=env['hand_counts'];env['experts']=experts
    return stream,env,meta

@torch.no_grad()
def run(model,updates=200,publish_every=100,tag='warm_refit'):
    folder=OUT/f'branches/{tag}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'start.json').exists():raise ValueError('Branch already started; inspect before deliberately restarting')
    source_hash=digest(SOURCE/'manifest.json');stream,env,meta=setup(SOURCE,model)
    reader=DirectCheckpoint(SOURCE.parent,identity=meta['identity'],progress=lambda **v:event(**v))
    latest,_=reader.latest();assert latest.resolve()==SOURCE.resolve(),'Source pointer changed'
    restored=reader.restore(stream)
    assert stream.iteration==meta['iteration'] and stream.online_average.count==meta['policy']['average_updates']
    state=torch.load(SOURCE/'solver.pt',weights_only=False);stream.checkpoint_growth=copy.deepcopy(state['growth'])
    # No average, regret, counter, topology or linear-weight reset.
    identity=dict(study='six_frontier_refit',source_manifest=source_hash,matrix_sha256=digest(model),
        source_iteration=stream.iteration,average_start=stream.online_average.start,tag=tag)
    save(folder/'environment.pt',{k:v.cpu() for k,v in env.items()});stream.frozen_environment=folder/'environment.pt'
    atomic(folder/'start.json',dict(identity=identity,restored=restored,additional_updates=updates,
        checkpoint_note='Source remains fully resumable; branch publications contain playable averages only.'))
    from scripts.pbs_resource_guard import ResourceGuard
    from scripts.run_pbs_large_overnight import opening_telemetry
    initial=dict(stage='refit_branch_start',tag=tag,update=stream.iteration,added_updates=0,
        average_count=stream.online_average.count,average_start=stream.online_average.start,
        **opening_telemetry(stream.top))
    atomic(folder/'initial.json',initial)
    guard=ResourceGuard();began=time.perf_counter();target=stream.iteration+updates
    for n in range(updates):
        pressure=guard.check(stream)
        if pressure:
            result=export(stream,folder/f'policy_{stream.iteration}',identity,progress=event)
            atomic(folder/'paused.json',dict(pressure=pressure,policy=result));return
        tick=time.perf_counter();stream.advance(1,record=False);torch.cuda.synchronize()
        row=dict(stage='refit_branch',tag=tag,update=stream.iteration,target=target,
            added_updates=n+1,seconds=time.perf_counter()-tick,total_seconds=time.perf_counter()-began,
            average_count=stream.online_average.count,average_start=stream.online_average.start,
            **opening_telemetry(stream.top))
        event(**row)
        with (folder/'training.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if (n+1)%publish_every==0 or n+1==updates:
            result=export(stream,folder/f'policy_{stream.iteration}',identity,progress=event)
            atomic(folder/'latest_policy.json',result);event(stage='branch_policy_ready',tag=tag,**result)
    assert digest(SOURCE/'manifest.json')==source_hash
    atomic(folder/'complete.json',dict(identity=identity,iteration=stream.iteration,seconds=time.perf_counter()-began,
        policy=result,source_unchanged=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('--updates',type=int,default=200)
    p.add_argument('--publish-every',type=int,default=100);p.add_argument('--tag',default='warm_refit');a=p.parse_args()
    run(a.model,a.updates,a.publish_every,a.tag)
