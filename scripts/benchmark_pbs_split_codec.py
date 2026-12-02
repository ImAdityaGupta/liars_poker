"""Test byte-plane compression on actual solver integers and full round trips."""
import argparse
import gc
import statistics
import time
import torch
from nvidia import nvcomp
from scripts.pbs_six_common import OUT, atomic, event
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_stream_engine import Arena, StreamEngine, uniform_counts
from scripts.pbs_gpu_state import GPUStateCodec,state_arrays
from scripts.pbs_split_regrets import split12,unsplit12,decode_split12,tr


def timed(fn,repeats=6):
    fn();torch.cuda.synchronize();rows=[]
    for _ in range(repeats):
        start=time.perf_counter();fn();torch.cuda.synchronize();rows.append(time.perf_counter()-start)
    return statistics.median(rows)


@torch.no_grad()
def main(a):
    d,t,_,net,_=load('game',512);torch.set_num_threads(8)
    n,l,edges=uniform_counts(68-a.second)
    arena=Arena([dict(second=a.second,batch=a.batch,nodes=n,leaves=l,edges=edges)],len(d))
    e=StreamEngine(arena,d,t,net,a.second,a.batch);e.compile_halves()
    roots=[d.new_full((a.batch,len(d)),1/len(d)) for _ in (0,1)];own=[torch.ones_like(z) for z in roots]
    for it in range(64):
        for seat in (0,1):e.run_half(seat,roots,own,it)
    codec=GPUStateCodec('ANS','fixed12',hands=len(d));c=codec.codec;rows=[]
    for name,z in state_arrays(e):
        if not z.numel():continue
        half=codec.half(z,name);q,s=half.encode(z,e.counter);n=q.numel()
        split=torch.empty(n+(n+1)//2,device='cuda',dtype=torch.uint8)
        decoded=torch.empty_like(q)
        split12[(tr.cdiv((n+1)//2,256),)](q,split,n,256)
        unsplit12[(tr.cdiv(n,256),)](split,decoded,n,256)
        assert torch.equal(q,decoded);del decoded
        out=torch.empty_like(z);reference=torch.empty_like(z);half.decode(reference)
        decode_split12[(tr.cdiv(n,256),)](split,s,out,n,256,enable_fp_fusion=False)
        assert torch.equal(reference,out);del reference
        for variant,source in [('plain16',q),('split12',split)]:
            cc,dc=codec.configuration(source.numel()*source.element_size())
            wrapped=nvcomp.as_array(source);packed=c.encode(wrapped,compression_config=cc)
            size=int(packed.buffer_size);host=torch.empty(size,dtype=torch.uint8,pin_memory=True)
            packed_gpu=torch.from_dlpack(packed).view(torch.uint8)[:size];host.copy_(packed_gpu)
            recv=torch.empty_like(packed_gpu);raw=torch.empty_like(source)
            def enc():
                if variant=='split12':split12[(tr.cdiv((n+1)//2,256),)](q,split,n,256)
                return c.encode(wrapped,compression_config=cc)
            def enc_reuse():
                if variant=='split12':split12[(tr.cdiv((n+1)//2,256),)](q,split,n,256)
                return c.encode(wrapped,out=packed,compression_config=cc)
            def dec():
                recv.copy_(host,non_blocking=True)
                c.decode(nvcomp.as_array(recv),out=nvcomp.as_array(raw),decompression_config=dc)
                if variant=='split12':decode_split12[(tr.cdiv(n,256),)](raw,s,out,n,256,enable_fp_fusion=False)
                else:
                    saved=half.q;half.q=raw;half.decode(out);half.q=saved
            def enc_copy():
                packed_next=enc();actual=int(packed_next.buffer_size)
                host.copy_(torch.from_dlpack(packed_next).view(torch.uint8)[:actual],non_blocking=True)
            row=dict(name=name,variant=variant,numel=n,bytes=size,encode=timed(enc),
                     encode_reuse=timed(enc_reuse),save=timed(enc_copy),load=timed(dec))
            rows.append(row);event(stage='split_codec_probe',**row)
            atomic(OUT/f'split_codec_{a.second}_{a.batch}.json',dict(rows=rows))
            del packed,packed_gpu,recv,raw,host;gc.collect();torch.cuda.empty_cache()
        del split,out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--second',type=int,default=20);p.add_argument('--batch',type=int,default=1)
    main(p.parse_args())
