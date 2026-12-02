"""GPU lossless compression of actual CFR buffers (raw and scaled-half)."""
import argparse
import gc
import time
import torch
from nvidia import nvcomp
from scripts.pbs_six_common import OUT,atomic,event


def tensor(array):return torch.from_dlpack(array)


@torch.no_grad()
def check(data,algorithm,repeats=3):
    stream=torch.cuda.current_stream().cuda_stream
    codec=nvcomp.Codec(algorithm=algorithm,cuda_stream=stream,
                       checksum_policy=nvcomp.ChecksumPolicy.COMPUTE_AND_VERIFY)
    src=nvcomp.as_array(data,cuda_stream=stream)
    # Warmup excludes first-use library setup and workspace allocation.
    compressed=codec.encode(src);decoded=codec.decode(compressed)
    torch.cuda.synchronize()
    assert torch.equal(tensor(decoded).view(torch.uint8).reshape(-1),data.view(torch.uint8).reshape(-1))
    del decoded
    start=time.perf_counter()
    for _ in range(repeats):compressed=codec.encode(src)
    torch.cuda.synchronize();enc=(time.perf_counter()-start)/repeats
    start=time.perf_counter()
    for _ in range(repeats):decoded=codec.decode(compressed)
    torch.cuda.synchronize();dec=(time.perf_counter()-start)/repeats
    assert torch.equal(tensor(decoded).view(torch.uint8).reshape(-1),data.view(torch.uint8).reshape(-1))
    return dict(algorithm=algorithm,raw_bytes=data.numel()*data.element_size(),compressed_bytes=compressed.buffer_size,
                encode_seconds=enc,decode_seconds=dec)


@torch.no_grad()
def main(a):
    assert torch.cuda.is_available();torch.set_num_threads(1)
    if a.smoke:
        z=torch.arange(65536,device='cuda',dtype=torch.int32)%17
        event(stage='nvcomp_smoke',**check(z,'LZ4'));return
    from scripts.run_pbs_continuation_policy import load
    from scripts.pbs_partition_reference import HalfPassEngine
    from scripts.pbs_combinatorial_tree import CombinatorialTree
    from scripts.pbs_regret_codec import ScaledHalf
    d,t,c,net,_=load('game',512)
    tree=CombinatorialTree(69,a.last,0,'cuda',4)
    e=HalfPassEngine(tree,d,t,net=net,graph=True);e.discard_average_storage()
    x=d.new_full((1,len(d)),1/len(d));e.compile(x,x);e.advance(256);torch.cuda.synchronize()
    rows=[]
    for name,z in [('real0',e.reg[0]),('real1',e.reg[1]),('choice',e.choice_reg),('response',e.response_reg)]:
        half=ScaledHalf(z);half.encode(z,e.counter)
        for encoding,data in [('f32',z.reshape(-1)),('half',half.q.view(torch.int16)),('scale',half.scale)]:
            for algorithm in a.algorithms:
                try:row=check(data,algorithm)
                except Exception as exc:
                    event(stage='nvcomp_infeasible',name=name,encoding=encoding,algorithm=algorithm,error=str(exc));continue
                row.update(name=name,encoding=encoding);rows.append(row)
                atomic(OUT/'nvcomp.json',dict(rows=rows));event(stage='nvcomp_benchmark',**row)
            torch.cuda.empty_cache()
        del half;gc.collect();torch.cuda.empty_cache()
    e.close();event(stage='nvcomp_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--last',type=int,default=8)
    p.add_argument('--algorithms',nargs='+',default=['LZ4','Snappy','Cascaded','Bitcomp','ANS','GDeflate','Zstd'])
    main(p.parse_args())
