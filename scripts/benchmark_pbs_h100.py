"""Full-tree H100 sweep, retaining one warmed solver across transport probes."""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import argparse
import json
import statistics
import time
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_six_frozen_game import frozen_game
from scripts.pbs_upper_trace import UpperTrace
from scripts.pbs_phase_timer import PhaseTimer


@torch.no_grad()
def main(a):
    folder=OUT/a.tag
    if folder.exists():raise FileExistsError(folder)
    folder.mkdir(parents=True)
    d,t,c,net,_,_=frozen_game(OUT/a.source,69);torch.set_num_threads(8);torch.manual_seed(161604)
    identity=json.loads((OUT/a.source/'trace.json').read_text())['identity']
    saved=UpperTrace(OUT/a.source,identity);x=d.new_full((1,len(d)),1/len(d))
    stream=StreamingOpening(d,t,net,x,x,target_nodes=a.target_nodes,max_batch=a.max_batch,
        leaf_rows=a.leaf_rows,precision='fixed12',algorithm='ANS',host_mode='slab',prefetch=True,
        early_average=True,raw_children=True,fast_storage=True,fast_children=True,fast_readonly=True,
        raw_child_limit=2**30,max_host_gib=170,fast_paths=True,child_pages=True,resident_averages=True,
        fused_pack=True,fast_cf=True,global_children=True,stable_children=True,merge_children=True,
        progress=event)
    # H100 rental has ~242GiB host RAM. Extra slab headroom avoids measuring
    # fragmentation-driven 120GiB host compactions as if they were GPU work.
    stream.codec.pool.max_bytes=a.pool_gib*2**30
    # Saved selected histories are remapped if the partition batch changes.
    by_history={history:(pi,bi) for pi,p in enumerate(stream.plans) for bi,history in enumerate(p['histories'])}
    for growth in saved.manifest.get('growth',[]):
        items=[]
        for old in growth['expansions']:
            mask=int(old['history']);low=mask&-mask;rest=mask^low;prefix=low|(rest&-rest)
            pi,bi=by_history[prefix];items.append(dict(old,plan=pi,batch=bi))
        stream.grow(items)
    writer=UpperTrace(folder,dict(nonresumable_performance_probe=True,source=a.source,settings=vars(a)),create=True)
    stream.trace_writer=writer;timer=PhaseTimer();timer.attach(stream);all_rows=[]
    def measure(label,n):
        rows=[]
        for i in range(n):
            timer.enabled=i==n-1
            profiler=None
            if a.profile_init and stream.iteration==0:
                import cProfile
                profiler=cProfile.Profile();profiler.enable()
            start=time.perf_counter();stream.advance(1,record=label=='initial');torch.cuda.synchronize()
            if profiler is not None:
                import pstats
                profiler.disable();profiler.dump_stats(str(folder/'initial.prof'))
                with (folder/'initial_profile.txt').open('w') as f:pstats.Stats(profiler,stream=f).sort_stats('cumtime').print_stats(45)
            row=dict(label=label,update=stream.iteration,seconds=time.perf_counter()-start,
                state_gib=stream.store.bytes/2**30,pinned_gib=stream.codec.pool.reserved/2**30,
                gpu_gib=torch.cuda.memory_allocated()/2**30,free_gpu_gib=torch.cuda.mem_get_info()[0]/2**30)
            rows.append(row);all_rows.append(row);atomic(folder/'timings.json',all_rows)
            event(stage='h100_sweep_update',tag=a.tag,**row)
            if timer.enabled:atomic(folder/f'{label}_phases.json',timer.finish())
        result=dict(label=label,median=statistics.median(r['seconds'] for r in rows[-3:]),rows=rows)
        atomic(folder/f'{label}.json',result);return result
    initial=measure('initial',6)
    stream.trace_writer=None
    if a.control:
        from scripts.pbs_h100_commands import command_loop
        command_loop(stream,folder,measure)
    if a.transport:
        from scripts.pbs_gpu_resident_probe import migrate,demigrate
        from scripts.pbs_h100_residency import migrate_split,demigrate_split
        info=migrate(stream.store,40*2**30);atomic(folder/'compressed_resident_info.json',info)
        measure('compressed_resident40',3);demigrate(stream.store);measure('host_control1',2)
        info=migrate_split(stream.store,40*2**30);atomic(folder/'packed_resident_info.json',info)
        measure('packed_resident40',3);demigrate_split(stream.store);measure('host_control2',2)
        for slots,norm,decode in ((0,True,False),(2,False,False),(4,False,False),(2,True,False),(0,False,True),(2,False,True)):
            torch.cuda.synchronize();stream.store.prefetcher.clear();stream.store.ready_events.clear()
            stream.codec.async_ring.clear();stream.codec.async_next=0;stream.codec.save_done=None
            stream.codec.encode_output=None;torch.cuda.empty_cache()
            stream.store.async_parents=slots>0;stream.codec.async_slots=max(1,slots)
            stream.codec.fused_normalize=norm;stream.store.prefetcher.predecode=decode
            label=f'async{slots}_norm{int(norm)}_decode{int(decode)}'
            measure(label,3)
        stream.codec.fused_normalize=False;stream.store.async_parents=False
        stream.store.prefetcher.clear();stream.store.prefetcher.predecode=False
        measure('host_final',3)
    atomic(folder/'complete.json',dict(passed=True,initial=initial,settings=vars(a),updates=stream.iteration))
    event(stage='h100_sweep_complete',tag=a.tag,updates=stream.iteration)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',default='benchmark_full10m_topology');p.add_argument('--tag',required=True)
    p.add_argument('--target-nodes',type=int,default=1200000);p.add_argument('--max-batch',type=int,default=64)
    p.add_argument('--leaf-rows',type=int,default=16384);p.add_argument('--transport',action='store_true')
    p.add_argument('--control',action='store_true')
    p.add_argument('--profile-init',action='store_true')
    p.add_argument('--pool-gib',type=int,default=192)
    main(p.parse_args())
