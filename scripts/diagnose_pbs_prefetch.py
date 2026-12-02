"""Large-frame DMA and decode parity, synchronized at each boundary."""
import argparse
import torch
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_stream_engine import Arena,StreamEngine,uniform_counts
from scripts.pbs_gpu_state import GPUStateCodec,RegretStore,state_arrays
from scripts.pbs_six_common import event


@torch.no_grad()
def main(a):
    torch.set_num_threads(8);d,t,c,net,_=load('game',512)
    n,l,edges=uniform_counts(60);plan=dict(second=8,batch=1,nodes=n,leaves=l,edges=edges)
    arena=Arena([plan],len(d));e=StreamEngine(arena,d,t,net,8,1);e.compile_halves()
    codec=GPUStateCodec('ANS','fixed12',hands=len(d),host_mode='slab');store=RegretStore(codec)
    roots=[d.new_full((1,len(d)),1/len(d)) for _ in (0,1)];prefix=[torch.ones_like(z) for z in roots]
    for it in range(16):
        for seat in (0,1):e.run_half(seat,roots,prefix,it)
    for key in range(4):store.save_half(key,e,0);store.save_half(key,e,1)
    store.enable_prefetch();store.prefetch(0)
    for key in range(4):
        slot=store.prefetcher.acquire(key);torch.cuda.synchronize()
        for name,z in state_arrays(e):
            if not z.numel():continue
            frame=store.frames[key][name];prepared=slot['views'][name]
            assert torch.equal(prepared['payload'].cpu(),frame.payload)
            assert torch.equal(prepared['scale'].cpu(),frame.scale)
            event(stage='prefetch_bytes_valid',key=key,name=name,address_mod16=prepared['payload'].data_ptr()%16)
            codec.load(frame,z,name,prepared);torch.cuda.synchronize()
            actual=z.clone();codec.load(frame,z,name);torch.cuda.synchronize()
            torch.testing.assert_close(actual,z,atol=0,rtol=0);del actual
        store.prefetcher.release(slot)
        if key+1<4:store.prefetch(key+1)
        e.run_half(0,roots,prefix,16);torch.cuda.synchronize()
        store.save_half(key,e,0);torch.cuda.synchronize()
    event(stage='large_prefetch_diagnostic_passed')


if __name__=='__main__':main(argparse.Namespace())
