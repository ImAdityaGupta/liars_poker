"""Equal-work CFR batch sweep; restore regrets, averages and RNG before returning."""
import copy
import gc
from pathlib import Path
import statistics
import time
import torch
from scripts.cfr69_four_storage import save_json

NAMES=[f'{n}_regret' for n in ('open','response','menu','first','second')]+['first_average','second_average']

@torch.inference_mode()
def tune(solver, root, total_deals=393216):
    root=Path(root)
    path=root/f'batch_sweep_{solver.iteration:05d}.json'
    tensors={n:getattr(solver,n).cpu().clone() for n in NAMES}
    iteration=solver.iteration
    numpy_rng=copy.deepcopy(solver.rng.bit_generator.state)
    cuda_rng=torch.cuda.get_rng_state().clone()
    cpu_rng=torch.get_rng_state().clone()
    def restore():
        for n,x in tensors.items():getattr(solver,n).copy_(x)
        solver.iteration=iteration
        solver.rng.bit_generator.state=copy.deepcopy(numpy_rng)
        torch.cuda.set_rng_state(cuda_rng);torch.set_rng_state(cpu_rng)
        # All deltas/visits and derived sampling caches are refreshed by update().
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    result=dict(status='running',iteration=iteration,total_deals_per_phase=total_deals,results=[],started=time.time())
    save_json(path,result)
    try:
        for batch in (32768,65536,98304,131072,196608,393216):
            assert total_deals%batch==0
            restore()
            row=dict(batch=batch,microbatches=total_deals//batch)
            try:
                solver.update(batch,row['microbatches'],2000000,524288)  # warmup excluded
                torch.cuda.reset_peak_memory_stats()
                records=[]
                for _ in range(3):
                    before=solver.store.lookup_seconds
                    before_calls=solver.store.calls
                    wall=time.perf_counter()
                    rec=solver.update(batch,row['microbatches'],2000000,524288)
                    rec.update(wall_seconds=time.perf_counter()-wall,
                               lookup_seconds=solver.store.lookup_seconds-before,
                               lookup_calls=solver.store.calls-before_calls)
                    records.append(rec)
                row.update(status='ok',median_seconds=statistics.median(r['wall_seconds'] for r in records),
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,records=records)
            except torch.cuda.OutOfMemoryError:
                row.update(status='oom')
            result['results'].append(row);save_json(path,result)
            print({'batch_sweep':row},flush=True)
        capacity=torch.cuda.get_device_properties(solver.device).total_memory/2**30
        eligible=[r for r in result['results'] if r['status']=='ok' and r['peak_allocated_gib']<capacity-3]
        if not eligible:raise RuntimeError('No safe batch configuration, including baseline')
        best=min(eligible,key=lambda r:r['median_seconds'])
        baseline=result['results'][0]
        if baseline in eligible and baseline['median_seconds']<=best['median_seconds']*1.05:
            best=baseline
        result.update(status='complete',selected={k:best[k] for k in ('batch','microbatches','median_seconds')},
                      seconds=time.time()-result['started'])
    finally:
        restore()
        # Exact round trip of persisted state, checked without an extra full GPU copy.
        for n,x in tensors.items():
            assert torch.equal(getattr(solver,n).cpu(),x),n
        assert solver.rng.bit_generator.state==numpy_rng
        assert torch.equal(torch.cuda.get_rng_state(),cuda_rng)
        result['training_state_restored']=True
        save_json(path,result)
    save_json(root/'selected_extension_batch.json',result['selected']|dict(source=str(path),total_deals=total_deals))
    return result['selected']
