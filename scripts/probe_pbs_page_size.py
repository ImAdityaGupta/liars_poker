"""Measure playable-policy compression without writing large candidate pages."""
import argparse
import gc
import json
import time
import torch
import zstandard as zstd
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_upper_trace import UpperTrace,prefix_indices
from scripts.pbs_trace_columns import TraceColumns
from scripts.pbs_partition_replay import PartitionReplay
from scripts.pbs_paged_policy import suffix_export


def compressed_bytes(tensor):
    cpu=tensor.detach().cpu().contiguous().reshape(-1)
    if not cpu.numel():return 0
    data=memoryview(cpu.numpy()).cast('B');codec=zstd.ZstdCompressor(level=3,write_checksum=True)
    return sum(len(codec.compress(data[i:i+16*2**20])) for i in range(0,len(data),16*2**20))


@torch.no_grad()
def main(a):
    d,t,c,net,_=load('game',512);torch.set_num_threads(8)
    folder=OUT/a.trace;ident=json.loads((folder/'trace.json').read_text())['identity']
    writer=UpperTrace(folder,ident);x=d.new_full((1,len(d)),1/len(d))
    stream=StreamingOpening(d,t,net,x,x,target_nodes=ident['target_nodes'],max_batch=ident['max_batch'],lazy_arena=True)
    writer.restore_top(stream.top);columns=TraceColumns(writer,prefix_indices(stream.top,stream.plans)).build()
    reach=stream.top.reaches(stream.top.average(),x,x);prefix=[z[:,stream.top.tree.boundary].clone() for z in reach]
    rows=[]
    for second in a.seconds:
        pi=next(i for i,p in enumerate(stream.plans) if p['second']==second);plan=stream.plans[pi];start=time.perf_counter()
        r=PartitionReplay(d,t,net,plan,pi,columns.read(pi),[x,x],precision=ident['precision']).advance()
        roots=[z[:,plan['positions']].squeeze(0) for z in prefix]
        p,bounds=suffix_export(r.parent,roots)
        sizes={}
        for dtype in (torch.float32,torch.float16):
            total=sum(compressed_bytes(z.to(dtype)) for z in [*p,*bounds]);sizes[str(dtype)]=total/plan['batch']
        row=dict(second=second,batch=plan['batch'],source_updates=writer.count,
                 bytes_per_history=sizes,seconds=time.perf_counter()-start,
                 real_probability_below_1e7=[float((z<1e-7).float().mean()) for z in p])
        rows.append(row);atomic(OUT/'page_size.json',dict(rows=rows));event(stage='page_size_probe',**row)
        del r,p,bounds;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--trace',default='full69_slab_v1');p.add_argument('--seconds',type=int,nargs='+',default=[1,8,16,32,48])
    main(p.parse_args())
