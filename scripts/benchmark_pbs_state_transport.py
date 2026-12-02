"""Measure actual regret encoding, PCIe, and parallel lossless compression."""
import argparse
import gc
import time
import numpy as np
import torch
from scripts.pbs_state_store import BlockCodec,write_packed,read_packed
from scripts.pbs_regret_codec import ScaledHalf
from scripts.pbs_partition_reference import HalfPassEngine
from scripts.pbs_combinatorial_tree import CombinatorialTree
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_six_common import OUT,atomic,event


@torch.no_grad()
def main(a):
    d,t,c,net,_=load('game',512)
    tree=CombinatorialTree(69,a.last,0,'cuda',4)
    e=HalfPassEngine(tree,d,t,net=net,graph=True)
    x=d.new_full((1,len(d)),1/len(d));e.discard_average_storage();e.compile(x,x);e.advance(128)
    torch.cuda.synchronize()
    records=[]
    for name,tensor in [('real0',e.reg[0]),('real1',e.reg[1]),('choice',e.choice_reg),('response',e.response_reg)]:
        codec=ScaledHalf(tensor,salt=23);start=time.perf_counter();q,scale=codec.encode(tensor,e.counter);torch.cuda.synchronize()
        encoding=time.perf_counter()-start
        hostq=torch.empty(q.shape,dtype=q.dtype,pin_memory=True)
        hosts=torch.empty(scale.shape,dtype=scale.dtype,pin_memory=True)
        start=time.perf_counter();hostq.copy_(q,non_blocking=True);hosts.copy_(scale,non_blocking=True);torch.cuda.synchronize()
        d2h=time.perf_counter()-start
        data=hostq.numpy().view(np.uint8)
        for workers in a.workers:
            for block in a.block_mib:
                bc=BlockCodec(workers,block*1024**2)
                start=time.perf_counter();packed=bc.encode(data);packed_scale=bc.encode(hosts.numpy());enc=time.perf_counter()-start
                dst=torch.empty_like(hostq,pin_memory=True)
                start=time.perf_counter();bc.decode_into(packed,dst.numpy());dec=time.perf_counter()-start
                assert torch.equal(hostq,dst)
                start=time.perf_counter();q.copy_(dst,non_blocking=True);torch.cuda.synchronize();h2d=time.perf_counter()-start
                row=dict(name=name,workers=workers,block_mib=block,raw_bytes=tensor.numel()*4,
                    encoded_bytes=q.numel()*2+scale.numel()*4,compressed_bytes=packed.compressed_bytes+packed_scale.compressed_bytes,
                    encode_gpu_seconds=encoding,d2h_seconds=d2h,h2d_seconds=h2d,
                    compress_seconds=enc,decompress_seconds=dec)
                records.append(row);event(stage='state_transport',**row)
                atomic(OUT/'state_transport.json',dict(rows=records))
                bc.close();del dst,packed,packed_scale
        del codec,hostq,hosts,q,scale;gc.collect();torch.cuda.empty_cache()
    e.close();event(stage='state_transport_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--last',type=int,default=8)
    p.add_argument('--workers',type=int,nargs='+',default=[4,8,16,24])
    p.add_argument('--block-mib',type=int,nargs='+',default=[4,16]);main(p.parse_args())
