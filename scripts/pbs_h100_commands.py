"""Bounded control loop for reusing a warmed benchmark, not production."""
import gc
import json
import time
import torch
from scripts.pbs_six_common import atomic,event


def command_loop(stream,folder,measure):
    inbox=folder/'requests';inbox.mkdir(exist_ok=True)
    atomic(folder/'ready.json',dict(ready=True,update=stream.iteration))
    done=set();child=None;parent=None;deadline=time.monotonic()+1800
    try:
        while time.monotonic()<deadline:
            requests=sorted(p for p in inbox.glob('*.json') if p.name not in done)
            if not requests:time.sleep(1);continue
            for path in requests:
                spec=json.loads(path.read_text());kind=spec['kind']
                event(stage='h100_command',request=path.name,kind=kind)
                if kind=='stop':return
                if kind=='measure':measure(spec['label'],spec.get('updates',3))
                elif kind=='kernel':
                    cfg=spec.get('config');torch.cuda.synchronize()
                    for e in stream.engines.values():e.graphs.clear()
                    # Once its last graph is freed, PyTorch retires that pool.
                    # Reusing the old token triggers a caching-allocator assert.
                    stream.arena.pool=torch.cuda.graph_pool_handle()
                    rows=spec.get('leaf_rows',stream.leaf_rows)
                    if rows!=stream.leaf_rows:
                        stream.leaf_rows=rows;stream.arena.leaf_rows=rows
                        for name in ('leaf_input','leaf_output'):
                            size=5*rows*len(stream.d)
                            stream.arena.buffers[name]=stream.d.new_empty(size)
                            stream.arena.capacities[name]=size
                    for e in stream.engines.values():
                        e.game_matmul_config=cfg;e.leaf_rows=rows
                        e.response_workspace=[stream.arena.buffers[name] for name in ('leaf_input','leaf_output')]
                        e.compile_halves()
                    stream.config=cfg;stream.active=None;gc.collect();torch.cuda.empty_cache()
                elif kind=='child_resident':
                    from scripts.pbs_h100_child_residency import ResidentChildPages
                    if child is not None:raise ValueError('Already resident')
                    child=ResidentChildPages(stream.global_manager,spec.get('gib',24)*2**30)
                    atomic(folder/'child_resident_info.json',dict(gib=child.bytes/2**30,pages=len(child.resident)))
                elif kind=='child_host':
                    if child:child.close();child=None
                elif kind=='parent_resident':
                    if parent is not None:raise ValueError('Already resident')
                    mode=spec.get('mode','packed')
                    if mode=='packed':
                        from scripts.pbs_h100_residency import migrate_split as migrate
                    else:
                        from scripts.pbs_gpu_resident_probe import migrate
                    parent=(mode,migrate(stream.store,spec.get('gib',30)*2**30))
                    atomic(folder/'packed_resident_info.json',parent)
                elif kind=='parent_host':
                    if parent and parent[0]=='packed':
                        from scripts.pbs_h100_residency import demigrate_split as demigrate
                    else:
                        from scripts.pbs_gpu_resident_probe import demigrate
                    demigrate(stream.store);parent=None
                elif kind=='transport':
                    torch.cuda.synchronize();stream.store.prefetcher.clear()
                    stream.store.ready_events.clear();stream.codec.async_ring.clear()
                    stream.codec.async_next=0;stream.codec.save_done=None;stream.codec.encode_output=None
                    stream.store.async_parents=spec.get('slots',0)>0;stream.codec.async_slots=max(1,spec.get('slots',0))
                    stream.codec.fused_normalize=spec.get('normalize',False)
                    stream.store.prefetcher.predecode=spec.get('predecode',False)
                elif kind=='fast_global_roots':stream.fast_global_roots=spec['enabled']
                elif kind=='check_fast_calls':
                    from types import SimpleNamespace
                    from scripts.check_pbs_h100_compute import main as check
                    threads=torch.get_num_threads()
                    try:check(SimpleNamespace(config='null',fast_calls=True))
                    finally:torch.set_num_threads(threads)
                elif kind=='fast_calls':
                    from scripts.pbs_fast_call_backup import enable,disable
                    torch.cuda.synchronize()
                    for e in stream.engines.values():e.graphs.clear()
                    stream.arena.pool=torch.cuda.graph_pool_handle()
                    for e in stream.engines.values():
                        (enable if spec['enabled'] else disable)(e);e.compile_halves()
                    stream.active=None
                else:raise ValueError(kind)
                done.add(path.name);atomic(folder/(path.stem+'_done.json'),dict(update=stream.iteration))
                deadline=time.monotonic()+1800
    finally:
        if child:child.close()
        if parent:
            if parent[0]=='packed':
                from scripts.pbs_h100_residency import demigrate_split as demigrate
            else:
                from scripts.pbs_gpu_resident_probe import demigrate
            demigrate(stream.store)
