"""Measure the real four-array solver frame, including API and GPU costs."""
import argparse
import gc
import json
import statistics
import time
import torch
from nvidia import nvcomp
from scripts.pbs_six_common import OUT, atomic, event
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_stream_engine import Arena, StreamEngine, uniform_counts
from scripts.pbs_gpu_state import GPUStateCodec, state_arrays


def timed(fn, repeats=8):
    fn(); torch.cuda.synchronize()
    rows=[]
    for _ in range(repeats):
        begin=time.perf_counter(); fn(); torch.cuda.synchronize()
        rows.append(time.perf_counter()-begin)
    return statistics.median(rows)


@torch.no_grad()
def main(a):
    d,t,_,net,_=load('game',512);torch.set_num_threads(8)
    n,l,edges=uniform_counts(68-a.second)
    arena=Arena([dict(second=a.second,batch=a.batch,nodes=n,leaves=l,edges=edges)],len(d))
    e=StreamEngine(arena,d,t,net,a.second,a.batch);e.compile_halves()
    roots=[d.new_full((a.batch,len(d)),1/len(d)) for _ in (0,1)]
    own=[torch.ones_like(z) for z in roots]
    for it in range(32):
        for seat in (0,1):e.run_half(seat,roots,own,it)
    codec=GPUStateCodec('ANS','fixed12',hands=len(d),host_mode='slab')
    arrays=[];stats=[]
    for name,z in state_arrays(e):
        if not z.numel():continue
        q,s=codec.half(z,name).encode(z,e.counter)
        arrays.append(q)
        sample=q.reshape(-1)[:min(q.numel(),8*2**20)].to(torch.int32)
        row=dict(name=name,numel=z.numel(),zero=float((sample==0).float().mean()),
                 below16=float((sample<16).float().mean()),below256=float((sample<256).float().mean()))
        stats.append(row);event(stage='compression_distribution',**row)
    c=codec.codec
    print('BatchArray init',nvcomp.BatchArray.__init__.__doc__,flush=True)
    src=nvcomp.as_arrays(arrays,cuda_stream=torch.cuda.current_stream().cuda_stream)
    cfg=c.compression_config([z.numel()*z.element_size() for z in arrays])
    dcfg=c.decompression_config(cfg)
    packed=c.encode(src,compression_config=cfg)
    out=[torch.empty_like(z) for z in arrays]
    dst=nvcomp.as_arrays(out,cuda_stream=torch.cuda.current_stream().cuda_stream)
    c.decode(packed,out=dst,decompression_config=dcfg)
    torch.cuda.synchronize()
    assert all(torch.equal(x,y) for x,y in zip(arrays,out))
    separate=[c.encode(nvcomp.as_array(z,cuda_stream=torch.cuda.current_stream().cuda_stream),compression_config=codec.configuration(z.numel()*2)[0]) for z in arrays]
    singles=nvcomp.as_arrays(separate,cuda_stream=torch.cuda.current_stream().cuda_stream)
    c.decode(singles,out=dst,decompression_config=dcfg);torch.cuda.synchronize()
    assert all(torch.equal(x,y) for x,y in zip(arrays,out))
    def enc_single():
        return [c.encode(nvcomp.as_array(z,cuda_stream=torch.cuda.current_stream().cuda_stream),compression_config=codec.configuration(z.numel()*2)[0]) for z in arrays]
    def enc_batch():return c.encode(src,compression_config=cfg)
    def dec_single():
        for z,p,y in zip(arrays,separate,out):
            c.decode(p,out=nvcomp.as_array(y,cuda_stream=torch.cuda.current_stream().cuda_stream),decompression_config=codec.configuration(z.numel()*2)[1])
    def dec_batch():c.decode(packed,out=dst,decompression_config=dcfg)
    rows={name:timed(fn) for name,fn in [('encode_single',enc_single),('encode_batch',enc_batch),('decode_single',dec_single),('decode_batch',dec_batch)]}
    rows['bytes_single']=[int(z.buffer_size) for z in separate]
    rows['bytes_batch']=[int(z.buffer_size) for z in packed]
    result=dict(second=a.second,batch=a.batch,stats=stats,timings=rows)
    atomic(OUT/f'compression_batch_{a.second}_{a.batch}.json',result)
    event(stage='compression_batch_complete',**result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--second',type=int,default=20);p.add_argument('--batch',type=int,default=1)
    main(p.parse_args())

