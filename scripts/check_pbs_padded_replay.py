"""Actual 246-hand grown partitions: padded versus original child batches."""
import gc
import time
import json
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_trace_policy import TraceOpening
from scripts.pbs_upper_trace import UpperTrace,prefix_indices
from scripts.pbs_trace_columns import TraceColumns
from scripts.pbs_partition_reference import HalfPassEngine
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_partition_replay import PartitionReplay
from scripts.pbs_gpu_state import state_arrays


@torch.no_grad()
def main():
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
    pub=TraceOpening(OUT/'full69_growth_stress_v1/policy_16')
    env=torch.load(pub.folder/'environment.pt',map_location='cuda',weights_only=True)
    from scripts.pbs_continuation_game_engine import ContinuationGameBank
    d,t=env['d'],env['truth'];net=ContinuationGameBank(d,t,env['experts'])
    x=d.new_full((1,len(d)),1/len(d));plans=pub.manifest['plans']
    top=HalfPassEngine(LargeTree(69,-1,0,d.device,2,[]),d,t,net=net,graph=False);top.compile(x,x)
    writer=UpperTrace(pub.folder,pub.manifest['identity'])
    cols=TraceColumns(writer,prefix_indices(top,plans)).build();rows=[]
    for pi in (35,95,83):
        reference=None;timings=[];errors=[]
        for pad in (False,True):
            start=time.perf_counter()
            r=PartitionReplay(d,t,net,plans[pi],pi,cols.read(pi),[x,x],precision='fixed12',
                growth=writer.manifest['growth'],counters=writer.counters(),
                average_start=pub.manifest['average_start'],averages=False)
            r.overlay.pad_children=pad;r.advance();torch.cuda.synchronize()
            timings.append(time.perf_counter()-start)
            if reference is None:reference=[z.cpu().clone() for _,z in state_arrays(r.parent)]
            else:
                for expected,(_,z) in zip(reference,state_arrays(r.parent)):
                    got=z.cpu();errors.append(float((expected-got).abs().max()) if got.numel() else 0.)
                    torch.testing.assert_close(expected,got,atol=2e-6,rtol=2e-5)
            del r;gc.collect();torch.cuda.empty_cache()
        row=dict(partition=pi,unbucketed_seconds=timings[0],bucketed_seconds=timings[1],max_regret_error=max(errors))
        rows.append(row);event(stage='padded_full_partition_passed',**row)
    atomic(OUT/'padded_full_replay.json',dict(passed=True,rows=rows))


if __name__=='__main__':main()
