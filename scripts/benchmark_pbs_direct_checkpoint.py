"""Full-size checkpoint cost plus fresh-process restart/continuation check."""
import argparse
import json
from pathlib import Path
import statistics
import time
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_direct_checkpoint import DirectCheckpoint


def top_state(stream):
    return dict(upper={name:[z.cpu().clone() for z in getattr(stream.top,name)] for name in ('reg','sums','p','value_sum')},
                early=stream.early.host.cpu().clone())


@torch.no_grad()
def probe(stream,folder,source):
    stream.trace_writer=None
    source_manifest=json.loads((OUT/source/'trace.json').read_text())
    from scripts.pbs_upper_trace import UpperTrace
    src=UpperTrace(OUT/source,source_manifest['identity'])
    stream.checkpoint_growth=[dict(iteration=0,expansions=g['expansions']) for g in src.manifest.get('growth',[])]
    baseline=[]
    for _ in range(3):
        t=time.perf_counter();stream.advance(1,record=False);torch.cuda.synchronize();baseline.append(time.perf_counter()-t)
    cp=DirectCheckpoint(folder/'restart',identity=dict(probe=source),progress=event)
    started=time.perf_counter();cp.start(stream,asynchronous=True)
    times=[]
    for _ in range(3):
        t=time.perf_counter();stream.advance(1,record=False);torch.cuda.synchronize();times.append(time.perf_counter()-t)
    result=cp.wait();wall=time.perf_counter()-started
    torch.save(top_state(stream),folder/'restart_expected.pt')
    report=dict(source=source,baseline=baseline,checkpoint_updates=times,checkpoint=result,
                combined_wall_seconds=wall,median_baseline=statistics.median(baseline),
                added_wall_seconds=wall-sum(baseline),expected_iteration=stream.iteration,continuation_updates=3)
    atomic(folder/'direct_checkpoint_probe.json',report);event(stage='direct_checkpoint_probe',**report)


@torch.no_grad()
def restore(tag):
    folder=OUT/tag;report=json.loads((folder/'direct_checkpoint_probe.json').read_text());source=report['source']
    from scripts.pbs_six_frozen_game import frozen_game
    from scripts.pbs_streaming_opening import StreamingOpening
    identity=json.loads((OUT/source/'trace.json').read_text())['identity']
    start=time.perf_counter();d,t,c,net,_,_=frozen_game(OUT/source,69);torch.set_num_threads(8)
    x=d.new_full((1,len(d)),1/len(d))
    stream=StreamingOpening(d,t,net,x,x,target_nodes=identity['target_nodes'],max_batch=identity['max_batch'],
        precision='fixed12',algorithm='ANS',host_mode='slab',prefetch=True,early_average=True,
        raw_children=True,fast_storage=True,fast_children=True,fast_readonly=True,raw_child_limit=2**30,
        max_host_gib=140,fast_paths=True,child_pages=True,resident_averages=True,fused_pack=True,
        fast_cf=True,global_children=True,stable_children=True,merge_children=True,progress=event,lazy_arena=True)
    cp=DirectCheckpoint(folder/'restart',identity=dict(probe=source),progress=event)
    result=cp.restore(stream);event(**{**result,'trace_manifest':None})
    read_seconds=time.perf_counter()-start;times=[]
    for _ in range(report['continuation_updates']):
        import cProfile,pstats
        profiler=cProfile.Profile() if not times else None
        if profiler:profiler.enable()
        tick=time.perf_counter();stream.advance(1,record=False);torch.cuda.synchronize();times.append(time.perf_counter()-tick)
        if profiler:
            profiler.disable();profiler.dump_stats(str(folder/'restore_first_update.pstats'))
            with (folder/'restore_first_update_profile.txt').open('w') as out:
                pstats.Stats(profiler,stream=out).sort_stats('cumulative').print_stats(45)
    expected=torch.load(folder/'restart_expected.pt',map_location='cpu',weights_only=False);actual=top_state(stream);error=0.
    for name,values in actual['upper'].items():
        for a,b in zip(values,expected['upper'][name]):
            if a.numel():error=max(error,float((a-b).abs().max()))
            torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
    torch.testing.assert_close(actual['early'],expected['early'],atol=2e-6,rtol=2e-5)
    row=dict(passed=True,read_seconds=read_seconds,first_updates=times,root_max_error=error,
             stored_gib=stream.store.bytes/2**30,total_seconds=time.perf_counter()-start)
    atomic(folder/'direct_restore_probe.json',row);event(stage='direct_restore_probe',**row)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--restore',required=True);restore(p.parse_args().restore)
