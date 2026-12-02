"""Same quantized states, converted in both directions and after compaction."""
import torch
from scripts.pbs_continuation_game_engine import ContinuationGameBank
from scripts.pbs_stream_engine import Arena,StreamEngine,uniform_counts
from scripts.pbs_gpu_state import GPUStateCodec,RegretStore,state_arrays
from scripts.pbs_paired_state import PairedState
from scripts.pbs_six_common import OUT,atomic,event

@torch.no_grad()
def main():
    torch.set_num_threads(4);torch.manual_seed(8291)
    h,k=246,12;d=torch.rand(h,h,device='cuda');d/=d.sum()
    truth=(torch.rand(h,h,k,device='cuda')>.5).float()
    net=ContinuationGameBank(d,truth,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    n,l,edges=uniform_counts(k-2)
    arena=Arena([dict(second=1,batch=2,nodes=n,leaves=l,edges=edges)],h)
    e=StreamEngine(arena,d,truth,net,1,2);e.compile_halves()
    source=GPUStateCodec('ANS','fixed12',host_mode='slab',split12=True,reuse_output=True,share_quant=True)
    source.fused_pack=True;store=RegretStore(source);store.enable_prefetch()
    roots=[torch.rand(2,h,device='cuda') for _ in (0,1)]
    ones=[torch.ones_like(z) for z in roots]
    maximum=0.
    for update in range(8):
        store.async_parents=update%2==1;source.async_slots=2
        for seat in (0,1):e.run_half(seat,roots,ones,update)
        if update==0:
            for seat in (0,1):store.save_half(0,e,seat)
            store.load(0,e)
        original=[z.clone() for _,z in state_arrays(e)]
        # Record normal frames as the authoritative quantization result.
        for seat in (0,1):store.save_half(1,e,seat)
        store.load(1,e);expected=[z.clone() for _,z in state_arrays(e)]
        for (_,z),v in zip(state_arrays(e),original):z.copy_(v)
        store.pair_backend=PairedState(store)
        for seat in (0,1):store.save_half(0,e,seat,defer_sync=True)
        store.prefetch(0)
        for _,z in state_arrays(e):z.zero_()
        store.load(0,e)
        for (_,z),v in zip(state_arrays(e),expected):
            maximum=max(maximum,float((z-v).abs().max()));torch.testing.assert_close(z,v,atol=0,rtol=0)
        store.codec.pool.compact(v for row in store.frames.values() for v in row.values())
        store.load(0,e)
        for (_,z),v in zip(state_arrays(e),expected):torch.testing.assert_close(z,v,atol=0,rtol=0)
        # Clear only the optional writer; bundled frames remain auto-readable.
        store.pair_backend=None
        event(stage='paired_storage_parity',update=update,max_error=maximum)
    atomic(OUT/'paired_storage_parity.json',dict(passed=True,updates=8,max_error=maximum))

if __name__=='__main__':main()
