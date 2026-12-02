"""Durable uniform-six plus selected-two opening training on one GPU.

Growth scores use the current CFR strategy (explicit heuristic). Played
policies are reconstructed with full linear, own-reach-weighted averaging.
The compact trace is the authoritative update journal. Opt-in compressed-state
images bound restart work independently of run length. Without those images,
legacy recovery requires full replay. Policy materialization is separate.
"""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import argparse
import gc
import json
import shutil
import statistics
import time
import signal
import traceback
import torch
from scripts.pbs_six_common import OUT,atomic,event,sha
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_continuation_game_engine import ContinuationGameBank
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_upper_trace import UpperTrace
from scripts.pbs_current_selection import selection_scores_current
from scripts.pbs_stream_selection import choose


class GracefulStop(Exception):pass


STOP_REQUESTED=False


def request_stop(signum,frame):
    global STOP_REQUESTED
    STOP_REQUESTED=True


@torch.no_grad()
def main(a):
    if a.updates<1 or a.selection_updates<1 or a.growth_stages<0 or a.extra_edges<0:
        raise ValueError('Invalid training schedule')
    if a.extra_edges and not a.growth_stages and not a.fixed_topology:raise ValueError('Extra edges require growth or a fixed topology')
    if a.fixed_topology and a.growth_stages:raise ValueError('Fixed topology must use zero selection/growth stages')
    torch.set_num_threads(a.cpu_threads)
    from scripts.pbs_six_frozen_game import frozen_game
    folder=OUT/a.tag
    d,truth,counts,net,model,game_meta=frozen_game(folder,a.claims)
    # The historical game loader sets one CPU thread. Restore the explicit
    # solver setting after it runs, also keeping resume numerical flags fixed.
    torch.set_num_threads(a.cpu_threads);torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True);torch.manual_seed(161604)
    target=a.target_final_updates if a.target_final_updates is not None else a.updates
    if target<a.updates:raise ValueError('An extension cannot reduce the original final-update target')
    x=d.new_full((1,len(d)),1/len(d))
    recipe=dict(version='uniform_six_v1',claims=a.claims,hands=len(d),matrix_sha=game_meta['matrix_sha256'],
                depth=6,extra_edges=a.extra_edges,growth_stages=a.growth_stages,selection_updates=a.selection_updates,
                selection='current_50_25_25',final_updates=a.updates,precision='fixed12',algorithm='ANS',
                target_nodes=a.target_nodes,max_batch=a.max_batch,leaf_rows=a.leaf_rows,host_mode='slab',
                commit_to_frontier=True,gadget_alpha=.5,later_updates=1024,later_extra_edges=65536,
                averages='linear_own_reach_restart_after_growth',storage='upper_trace_plus_paged_materialization')
    fixed_items=None
    if a.fixed_topology:
        from scripts.pbs_fixed_topology import load_topology
        fixed_items,topology_sha,source_identity=load_topology(a.fixed_topology)
        if source_identity.get('claims')!=a.claims:raise ValueError('Fixed topology claim count differs')
        recipe.update(fixed_topology_sha256=topology_sha,selection='frozen_preselected_topology')
    exists=(folder/'trace.json').exists()
    if exists and not a.resume:raise ValueError('Existing progress: explicitly --resume, or choose a new tag')
    writer=UpperTrace(folder,recipe,create=not exists)
    checkpoint=None;checkpoint_schedule=None
    recovering=exists and writer.count>0
    writer.manifest['target_final_updates']=target;writer.flush()
    def check_stop():
        if STOP_REQUESTED or (folder/'STOP').exists():
            if checkpoint_schedule is not None:checkpoint_schedule.save(stream,writer,force=True)
            state=dict(stage='paused_at_committed_update',update=writer.count,tag=a.tag,
                       resume_command=f'python -m scripts.run_pbs_uniform_six --tag {a.tag} --resume [same settings]')
            atomic(folder/'status.json',state);event(**state);raise GracefulStop()
    check_stop()
    atomic(folder/'status.json',dict(stage='recovering_saved_updates' if recovering else 'initializing_stream',
        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),tag=a.tag,update=writer.count))
    stream=StreamingOpening(d,truth,net,x,x,target_nodes=a.target_nodes,max_batch=a.max_batch,
        precision='fixed12',algorithm='ANS',leaf_rows=a.leaf_rows,max_host_gib=a.host_gib,host_mode='slab',
        prefetch=a.prefetch,progress=event,lazy_arena=recovering or bool(fixed_items),trace_writer=None if recovering else writer,early_average=True,
        raw_children=a.raw_children,fast_storage=a.fast_storage,fast_children=a.fast_children,fast_readonly=a.fast_readonly,
        raw_child_limit=a.raw_child_limit,async_d2h=a.async_d2h,pinned_averages=a.pinned_averages,
        fast_paths=a.fast_paths,child_pages=a.child_pages,resident_averages=a.resident_averages,async_slots=a.async_slots,
        fused_pack=a.fused_pack,fused_normalize=a.fused_normalize,fast_cf=a.fast_cf,global_children=a.global_children,
        stable_children=a.stable_children,merge_children=a.merge_children,paired_state=a.paired_state,predecode=a.predecode,fast_calls=a.fast_calls)
    if a.pool_gib:
        stream.codec.pool.max_bytes=int(a.pool_gib*2**30)
    stream.hand_counts=counts
    stream.frozen_environment=model
    stream.average_max_gib=a.average_gib
    if fixed_items is not None and not recovering:
        from scripts.pbs_fixed_topology import remap_topology
        if writer.manifest.get('growth'):
            if len(writer.manifest['growth'])!=1 or writer.manifest['growth'][0]['iteration']!=0:
                raise ValueError('Unexpected existing fixed-tree journal')
            stream.trace_writer=None
            stream.grow(writer.manifest['growth'][0]['expansions'])
            stream.trace_writer=writer
        else:
            stream.grow(remap_topology(stream.plans,fixed_items))
        added=stream.overlay.added_edges
        if not 0 <= a.extra_edges-added <= 128:raise ValueError(f'Fixed tree has {added} extra edges, expected about {a.extra_edges}')
        writer.manifest['growth_complete']=True;writer.flush()
        event(stage='fixed_topology_loaded',selected_nodes=len(fixed_items),extra_edges=added,update=0,selection_updates=0)
    del fixed_items
    if recovering:
        if (folder/'restart'/'LATEST.json').exists():
            from scripts.pbs_checkpoint_resume import recover_direct
            recover_direct(stream,writer,progress=event,max_tail=a.checkpoint_max_tail,mode=a.checkpoint_recovery)
        else:
            if (a.checkpoint_seconds or a.checkpoint_every) and a.checkpoint_recovery=='rollback' and writer.count>2:
                raise ValueError('No full checkpoint exists; refusing long replay. Explicitly choose replay or a new run.')
            from scripts.pbs_stream_recovery import recover
            recover(stream,writer,progress=event)
    if a.online_average:
        if not (a.checkpoint_every or a.checkpoint_seconds):raise ValueError('Online policy storage requires direct checkpoints')
        if stream.online_average is None:
            stream.start_online_average(chunk=a.average_chunk,max_gib=a.average_gib,algorithm='BITMAP')
            writer.manifest['online_average_start']=stream.iteration;writer.flush()
            event(stage='full_online_average_started',update=stream.iteration,first_weight=1,
                  note='Regrets and regret counters retained; full average restarted at every depth')
    if a.checkpoint_every or a.checkpoint_seconds:
        from scripts.pbs_direct_checkpoint import DirectCheckpoint
        from scripts.pbs_checkpoint_schedule import CheckpointSchedule
        checkpoint=DirectCheckpoint(folder/'restart',identity=writer.identity,progress=event)
        checkpoint_schedule=CheckpointSchedule(checkpoint,seconds=a.checkpoint_seconds,every=a.checkpoint_every)
        if recovering and (folder/'restart'/'LATEST.json').exists():
            checkpoint_schedule.restored(stream.iteration,len(writer.manifest.get('growth',[])))
            # A replayed journal tail must itself become durable before new work.
            _,recovery_meta=checkpoint.latest()
            if stream.iteration>recovery_meta['iteration']:
                checkpoint_schedule.last_iteration=recovery_meta['iteration']
                checkpoint_schedule.save(stream,writer,force=True)
    from scripts.pbs_resource_guard import ResourceGuard
    resource_guard=ResourceGuard()
    timings=[];runstart=time.perf_counter()
    initial_trace_bytes=writer.manifest['committed_bytes']
    base_edges=stream.top.tree.e+sum(p['batch']*sum(p['edges']) for p in stream.plans)
    source={p.name:sha(p) for p in (OUT.parents[1]/'scripts').glob('pbs_*.py') if p.name in (
        'pbs_streaming_opening.py','pbs_stream_engine.py','pbs_gpu_state.py','pbs_regret_codec.py',
        'pbs_stream_overlay.py','pbs_current_selection.py','pbs_state_prefetch.py')}
    atomic(folder/'source.json',dict(files=source,model=str(model),torch=torch.__version__))
    atomic(folder/'execution.json',dict(fast_storage=a.fast_storage,fast_children=a.fast_children,
                                      fast_readonly=a.fast_readonly,leaf_rows=a.leaf_rows,
                                      raw_child_limit=a.raw_child_limit,async_d2h=a.async_d2h,pinned_averages=a.pinned_averages,
                                      fast_paths=a.fast_paths,child_pages=a.child_pages,resident_averages=a.resident_averages,async_slots=a.async_slots,
                                      fused_pack=a.fused_pack,fused_normalize=a.fused_normalize,fast_cf=a.fast_cf,
                                      global_children=a.global_children,stable_children=a.stable_children,
                                      merge_children=a.merge_children,paired_state=a.paired_state,predecode=a.predecode,
                                      fast_calls=a.fast_calls,checkpoint_seconds=a.checkpoint_seconds,checkpoint_recovery=a.checkpoint_recovery,
                                      host_gib=a.host_gib,pool_gib=stream.codec.pool.max_bytes/2**30,
                                      online_average=stream.online_average is not None,
                                      average_start=stream.online_average.start if stream.online_average is not None else stream.stage_start))
    def publish_snapshot():
        if stream.online_average is not None:
            saved=checkpoint_schedule.save(stream,writer,force=True)
            event(stage='direct_average_policy_available',update=stream.iteration,
                  average_updates=stream.online_average.count,checkpoint=str(folder/'restart/LATEST.json'),
                  retention='two rolling fully playable checkpoints; no historical replay required')
            return
        from scripts.pbs_trace_policy import publish
        policy_folder=folder/f'policy_{stream.iteration}'
        if not (policy_folder/'policy.json').exists():
            publish(stream,writer,policy_folder,metrics=dict(updates=stream.iteration,
                final_updates=stream.iteration-stream.stage_start,
                edges=base_edges+(stream.overlay.added_edges if stream.overlay else 0),
                later_recipe=dict(gadget_alpha=.5,updates=1024,extra_edges=65536,
                                  growth_passes=4,selection_updates=16,max_depth=8,terminal_cutoff=10)))
    def update(stage):
        check_stop()
        pressure=resource_guard.check(stream)
        if pressure is not None:
            if checkpoint_schedule is None:raise RuntimeError('Resource pressure requires a checkpoint to pause safely')
            checkpoint_schedule.save(stream,writer,force=True)
            paused=dict(stage='paused_resource_guard',update=stream.iteration,tag=a.tag,
                        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**pressure)
            atomic(folder/'status.json',paused);event(**{k:v for k,v in paused.items() if k!='utc'})
            raise GracefulStop()
        if checkpoint_schedule is not None:checkpoint_schedule.save(stream,writer)
        if shutil.disk_usage(folder).free<2*2**30:raise RuntimeError('Disk guard: preserve the committed trace and add space before resume')
        profiler=None
        if a.profile_update==stream.iteration+1:
            import cProfile
            profiler=cProfile.Profile();profiler.enable()
        started=time.perf_counter()
        try:stream.advance(1);torch.cuda.synchronize()
        finally:
            if profiler:
                import pstats
                profiler.disable();profiler.dump_stats(str(folder/f'update_{a.profile_update}.pstats'))
                with (folder/f'update_{a.profile_update}_profile.txt').open('w') as output:
                    pstats.Stats(profiler,stream=output).sort_stats('cumulative').print_stats(55)
        seconds=time.perf_counter()-started
        timings.append(seconds);recent=statistics.median(timings[-8:])
        growth=len(writer.manifest.get('growth',[]));added=stream.overlay.added_edges if stream.overlay else 0
        remaining=(a.growth_stages-growth)*a.selection_updates+target if stage=='growing' else target-(stream.iteration-stream.stage_start)
        state=dict(stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            update=stream.iteration,phase_update=stream.iteration-stream.stage_start,
            phase_updates=a.selection_updates if stage=='growing' else target,
            growth_stages=growth,target_growth_stages=a.growth_stages,edges=base_edges+added,extra_edges=added,
            fixed_topology=bool(a.fixed_topology),
            seconds_per_update=seconds,recent_seconds_per_update=recent,
            cfr_minutes_remaining_estimate=max(0,remaining)*recent/60,
            estimate_excludes_growth_scoring_and_materialization=True,
            stored_state_gib=stream.store.bytes/2**30,pinned_gib=stream.codec.pool.reserved/2**30,
            gpu_allocated_gib=torch.cuda.memory_allocated()/2**30,trace_mib=writer.manifest['committed_bytes']/2**20,
            disk_free_gib=shutil.disk_usage(folder).free/2**30)
        bytes_per_update=(writer.manifest['committed_bytes']-initial_trace_bytes)/max(1,len(timings))
        state['additional_trace_gib_estimate']=max(0,remaining)*bytes_per_update/2**30
        state['recovery_requires_replay']=checkpoint is None
        if stream.online_average is not None:
            avg=stream.online_average
            state.update(average_start=avg.start,averaged_updates=avg.count,average_storage_gib=avg.bytes/2**30,
                         average_pinned_gib=avg.sparse.codec.pool.reserved/2**30,
                         average_record_seconds=avg.seconds,policy_storage='direct_sparse_average',
                         policy_requires_replay=False)
            avg.seconds=0.
        state['checkpoint_interval']=a.checkpoint_every
        state['checkpoint_interval_seconds']=a.checkpoint_seconds
        state['checkpoint_recovery']=a.checkpoint_recovery
        state['checkpoint_max_tail']=a.checkpoint_max_tail if checkpoint is not None else None
        if checkpoint is not None and checkpoint.result is not None:
            state['checkpoint_update']=checkpoint.result['iteration']
            state['checkpoint_seconds']=checkpoint.result['seconds']
            state['checkpoint_age_updates']=stream.iteration-checkpoint.result['iteration']
        if a.claims==69:
            from scripts.run_pbs_large_overnight import opening_telemetry
            state.update(opening_telemetry(stream.top))
        atomic(folder/'status.json',state)
        with (folder/'training.jsonl').open('a') as f:f.write(json.dumps(state,allow_nan=False)+'\n')
        event(**{k:v for k,v in state.items() if k!='utc'})
        if checkpoint_schedule is not None:checkpoint_schedule.save(stream,writer)
        if stream.online_average is not None and stream.online_average.count==2:
            checkpoint_schedule.save(stream,writer,force=True)
        if a.pause_after_update and stream.iteration>=a.pause_after_update:
            if checkpoint_schedule is None:raise ValueError('Validation pause needs a complete checkpoint')
            checkpoint_schedule.save(stream,writer,force=True)
            paused=dict(stage='paused_at_committed_update',update=stream.iteration,tag=a.tag,
                        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),reason='planned checkpoint migration check')
            atomic(folder/'status.json',paused);event(**{k:v for k,v in paused.items() if k!='utc'});raise GracefulStop()
        if stage=='final_cfr' and stream.iteration-stream.stage_start in (256,512,1024,2048,4096):
            publish_snapshot()
    while not writer.manifest.get('growth_complete') and len(writer.manifest.get('growth',[]))<a.growth_stages:
        while stream.iteration-stream.stage_start<a.selection_updates:update('growing')
        check_stop()
        begun=time.perf_counter();scores=selection_scores_current(stream,progress=event)
        stage=len(writer.manifest.get('growth',[]));used=stream.overlay.added_edges if stream.overlay else 0
        items,cost,detail=choose(stream,scores,a.extra_edges*(stage+1)//a.growth_stages-used)
        del scores;gc.collect()
        atomic(folder/f'growth_{stage+1:02d}.json',dict(iteration=stream.iteration,seconds=time.perf_counter()-begun,**detail))
        event(stage='growth_selected',growth_stage=stage+1,seconds=time.perf_counter()-begun,**detail)
        if not items:break
        stream.grow(items)
    if not writer.manifest.get('growth_complete'):
        writer.manifest['growth_complete']=True;writer.flush()
    while stream.iteration-stream.stage_start<target:update('final_cfr')
    atomic(folder/'training_complete.json',dict(recipe=recipe,updates=stream.iteration,stage_start=stream.stage_start,
            edges=base_edges+(stream.overlay.added_edges if stream.overlay else 0),elapsed_seconds=time.perf_counter()-runstart,
            trace_bytes=writer.manifest['committed_bytes'],requires_materialization=stream.online_average is None))
    publish_snapshot()
    previous=json.loads((folder/'status.json').read_text())
    atomic(folder/'status.json',{**previous,'stage':'training_complete_trace_saved',
                               'update':stream.iteration,'updates':stream.iteration,
                               'cfr_minutes_remaining_estimate':0})
    event(stage='uniform_six_training_complete',tag=a.tag,updates=stream.iteration)
    if checkpoint_schedule is not None:checkpoint_schedule.save(stream,writer,force=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='production');p.add_argument('--resume',action='store_true')
    p.add_argument('--claims',type=int,default=69);p.add_argument('--extra-edges',type=int,default=10000000)
    p.add_argument('--fixed-topology',help='Saved trace folder supplying selected edges; requires --growth-stages 0 and does no selection updates')
    p.add_argument('--growth-stages',type=int,default=16);p.add_argument('--selection-updates',type=int,default=16)
    p.add_argument('--updates',type=int,default=8192);p.add_argument('--target-nodes',type=int,default=900000)
    p.add_argument('--target-final-updates',type=int,help='Extend the schedule without changing the original policy identity')
    p.add_argument('--profile-update',type=int,default=0,help='Profile one complete global update for engineering')
    p.add_argument('--max-batch',type=int,default=32);p.add_argument('--leaf-rows',type=int,default=16384)
    p.add_argument('--host-gib',type=float,default=140);p.add_argument('--cpu-threads',type=int,default=8)
    p.add_argument('--pool-gib',type=float,default=0,help='Override pinned host-pool limit; 192 GiB was validated on the selected 5090 with 239 GiB host RAM')
    p.add_argument('--prefetch',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--raw-children',action=argparse.BooleanOptionalAction,default=False,
                   help='Bit-pack small child states without ANS; identical quantized integers')
    p.add_argument('--fast-storage',action='store_true',help='Lossless split12 layout, reusable output, shared quantizer scratch')
    p.add_argument('--fast-children',action='store_true',help='Bulk CF support check and one completion fence per parent')
    p.add_argument('--fast-readonly',action='store_true',help='Batched read-only latent-game contractions during selection')
    p.add_argument('--raw-child-limit',type=int,default=1048576,help='Maximum child-array integer count for exact raw12 transport; host-memory guard still applies')
    p.add_argument('--async-d2h',action='store_true',help='Overlap parent state writes with the following computation using explicit CUDA events')
    p.add_argument('--pinned-averages',action='store_true',help='Write exact first-four policy sums directly to pinned host memory without a per-partition CPU fence')
    p.add_argument('--resident-averages',action='store_true',help='Keep the small first-four policy sums on GPU')
    p.add_argument('--fast-paths',action='store_true',help='Compute selected child reaches directly along each four-action path')
    p.add_argument('--child-pages',action='store_true',help='Coalesce raw child state transfers and original-group quantization')
    p.add_argument('--async-slots',type=int,default=1,help='Reusable parent encode buffers for async D2H')
    p.add_argument('--fused-pack',action='store_true',help='Fuse existing fixed12 quantization and lossless split packing')
    p.add_argument('--fused-normalize',action='store_true',help='Fuse split12 decoding with exact policy normalization')
    p.add_argument('--fast-cf',action='store_true',help='Propagate only the consumed opponent reach in non-averaging half-passes')
    p.add_argument('--fast-calls',action='store_true',help='Use validated direct CALL indexing kernels')
    p.add_argument('--global-children',action='store_true',help='Batch selected child solves across parents using exact quantized path probabilities')
    p.add_argument('--stable-children',action='store_true',help='Use a fixed child contraction kernel; kernel history is recorded for exact replay')
    p.add_argument('--merge-children',action='store_true',help='Merge child arithmetic batches with the reproducible contraction kernel')
    p.add_argument('--paired-state',action='store_true',help='Compress each parent half-pass as one lossless packed payload')
    p.add_argument('--predecode',action='store_true',help='Decompress the next parent largest array on its prefetch stream')
    p.add_argument('--checkpoint-every',type=int,default=0,help='Opt-in direct compressed-state checkpoint interval; requires two full images of disk space')
    p.add_argument('--checkpoint-max-tail',type=int,default=32,help='Refuse direct checkpoint replay beyond this many global updates')
    p.add_argument('--checkpoint-seconds',type=float,default=0,help='Time-based direct images; use 3000 for a margin below one hour, first image after two updates')
    p.add_argument('--checkpoint-recovery',choices=['rollback','replay'],default='rollback',help='Rollback solver and journal to latest image; replay is explicit opt-in')
    p.add_argument('--online-average',action='store_true',help='Retain lossless full-tree averages; on migration restart linear weights at one without resetting regrets')
    p.add_argument('--average-chunk',type=int,default=64*2**20,help='Bounded averaging workspace, in float32 elements')
    p.add_argument('--average-gib',type=float,default=60,help='Maximum pinned space for the passive average recorder')
    p.add_argument('--pause-after-update',type=int,default=0,help='Save and pause at this absolute update for a bounded recovery check')
    a=p.parse_args()
    if a.checkpoint_every<0 or a.checkpoint_seconds<0 or a.checkpoint_max_tail<1 or a.pool_gib<0:
        p.error('Invalid checkpoint interval or replay limit')
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    from scripts.pbs_run_lock import exclusive_run,RunBusy
    try:
        with exclusive_run(OUT/a.tag):main(a)
    except GracefulStop:pass
    except RunBusy as error:
        print(str(error),flush=True);raise SystemExit(2)
    except Exception:
        state=dict(stage='failed_progress_preserved',tag=a.tag,error=traceback.format_exc())
        atomic(OUT/a.tag/'status.json',state);event(**state);raise
