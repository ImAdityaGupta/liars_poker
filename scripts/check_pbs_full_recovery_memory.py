"""Replay the failing and largest full-size partitions without a 165-part wait."""
import gc
import time
import torch
from scripts.pbs_six_common import OUT,event,atomic
from scripts.pbs_six_frozen_game import frozen_game
from scripts.pbs_upper_trace import UpperTrace,prefix_indices
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_trace_columns import TraceColumns
from scripts.pbs_replay_workspace import ReplayWorkspace
from scripts.pbs_partition_replay import PartitionReplay
from scripts.pbs_stream_recovery import store_recovered_partition


@torch.no_grad()
def main(fast=False):
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
    folder=OUT/'full69_growth_stress_v1'
    d,t,c,net,_,_=frozen_game(folder,69)
    w=UpperTrace(folder,__import__('json').loads((folder/'trace.json').read_text())['identity'])
    x=d.new_full((1,len(d)),1/len(d))
    stream=StreamingOpening(d,t,net,x,x,target_nodes=1200000,max_batch=64,precision='fixed12',
        algorithm='ANS',host_mode='slab',lazy_arena=True,raw_children=True,fast_storage=fast,fast_children=fast,fast_readonly=fast)
    growth=w.manifest['growth'];stage_start=growth[-1]['iteration']
    cols=TraceColumns(w,prefix_indices(stream.top,stream.plans)).build()
    workspace=ReplayWorkspace(d,t,net,stream.plans,growth=growth,averages=False)
    rows=[]
    for pi in (83,95,35,84):
        start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        r=PartitionReplay(d,t,net,stream.plans[pi],pi,cols.read(pi),[x,x],precision='fixed12',
            growth=growth,counters=w.counters(),average_start=stage_start,averages=False,
            progress=event,workspace=workspace,quant_codec=stream.codec)
        r.advance();store_recovered_partition(stream,r,pi);torch.cuda.synchronize()
        rows.append(dict(partition=pi,seconds=time.perf_counter()-start,
            peak_gib=torch.cuda.max_memory_allocated()/2**30,state_gib=stream.store.bytes/2**30))
        event(stage='recovery_memory_partition_passed',**rows[-1])
        del r;gc.collect();torch.cuda.empty_cache()
    atomic(OUT/('recovery_memory_fast.json' if fast else 'recovery_memory_check.json'),dict(passed=True,rows=rows))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--fast',action='store_true');main(p.parse_args().fast)
