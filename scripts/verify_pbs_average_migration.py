"""CPU-only verification of the first complete production average checkpoint."""
import json
import time
import torch
from scripts.pbs_six_common import OUT,atomic
from scripts.pbs_upper_trace import UpperTrace
from scripts.pbs_checkpoint_policy import CheckpointOpening


def main():
    torch.set_num_threads(4)
    folder=OUT/'production_uniform6_fixed10m_20261130'
    started=time.perf_counter();opening=CheckpointOpening.load(folder)
    meta=opening.manifest
    assert meta['iteration']==2264 and opening.average_start==2262 and opening.average_count==2
    state=torch.load(opening.folder/'solver.pt',map_location='cpu',weights_only=False)
    assert int(state['upper']['counter'])==2264
    trace=UpperTrace(folder,meta['identity'])
    # The compact journal stores P1's root rows; the upper engine also has
    # forced terminal-CALL rows outside that journal slice.
    actual=[opening.upper[0][0,:opening.k],opening.upper[1][0]]
    sums=[torch.zeros_like(z) for z in actual]
    for i in range(2262,2264):
        arrays,info=trace.record(i)
        assert info['average_start']==2262
        for seat in (0,1):sums[seat].add_((i-2262+1)*torch.from_numpy(arrays[seat].copy()))
    error=max(float((a-b).abs().max()) for a,b in zip(sums,actual))
    for a,b in zip(sums,actual):torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-6)
    queries=[]
    for ply in range(8):
        history=(1<<ply)-1
        if not opening.covers(history):continue
        tick=time.perf_counter();rows=opening.rows(history)
        assert bool(torch.isfinite(rows).all()) and bool((rows>=0).all())
        torch.testing.assert_close(rows.sum(1),torch.ones(len(rows)),rtol=1e-6,atol=1e-6)
        queries.append(dict(ply=ply,seconds=time.perf_counter()-tick))
    selected=next(int(h) for h in opening.children if int(h).bit_length()<opening.k-1)
    for history in (selected,selected|(1<<selected.bit_length())):
        tick=time.perf_counter();rows=opening.rows(history)
        assert bool(torch.isfinite(rows).all()) and bool((rows>=0).all())
        torch.testing.assert_close(rows.sum(1),torch.ones(len(rows)),rtol=1e-6,atol=1e-6)
        queries.append(dict(ply=history.bit_count(),selected_extension=True,seconds=time.perf_counter()-tick))
    bounds=[]
    # Late anchors bound this access-path check; all anchor arithmetic was
    # already compared against an independent full-tree reference on GPU.
    for seat in (0,1):
        history=sum(1<<c for c in range(55,60+seat));tick=time.perf_counter()
        summary=opening.summary(history,seat,'cpu')
        assert bool(torch.isfinite(summary.opponent_value).all())
        bounds.append(dict(seat=seat,seconds=time.perf_counter()-tick))
    assert not torch.cuda.is_initialized()
    result=dict(passed=True,checkpoint=str(opening.folder),iteration=meta['iteration'],
        average_start=2262,average_count=2,linear_weights=[1,2],upper_sum_max_error=error,
        regret_counter=int(state['upper']['counter']),queries=queries,handoff_bounds=bounds,
        read_mib=opening.read_bytes/2**20,replayed_updates=0,cuda_initialized=False,
        seconds=time.perf_counter()-started)
    atomic(folder/'averaging_migration_verified.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
