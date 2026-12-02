"""Fused split12 decode/normalization must equal the two existing operations."""
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_stream_engine import Arena,StreamEngine,uniform_counts
from scripts.pbs_gpu_state import GPUStateCodec,RegretStore,state_arrays
from scripts.pbs_continuation_game_engine import ContinuationGameBank


@torch.no_grad()
def main():
    torch.manual_seed(1423);torch.set_num_threads(8);rows=[]
    for k,h,batch in ((12,11,3),(18,246,2)):
        d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
        t=(torch.rand(h,h,k,device='cuda')>.5).float();t=torch.maximum(t,t.transpose(0,1))
        net=ContinuationGameBank(d,t,torch.rand(k,2,2,h,h,device='cuda')*2-1)
        n,l,edges=uniform_counts(k-2);plan=dict(second=1,batch=batch,nodes=n,leaves=l,edges=edges)
        e=StreamEngine(Arena([plan],h),d,t,net,1,batch);e.compile_halves()
        codec=GPUStateCodec('ANS','fixed12',host_mode='slab',split12=True,reuse_output=True,share_quant=True)
        store=RegretStore(codec);e.counter.fill_(17)
        for name,z in state_arrays(e):
            z.uniform_();z[z<.7]=0
        # Include nodes with no positive regret at all.
        for z in e.reg:z[:,:50]=0
        store.save_half(0,e,0);store.save_half(0,e,1)
        store.load(0,e);reg=[z.clone() for z in e.reg];policy=[z.clone() for z in e.p]
        codec.fused_normalize=True;store.load(0,e)
        for a,b in zip(reg,e.reg):assert torch.equal(a,b)
        for a,b in zip(policy,e.p):assert torch.equal(a,b)
        row=dict(claims=k,hands=h,batch=batch,passed=True,max_error=0.)
        rows.append(row);event(stage='fused_normalize_parity',**row)
    atomic(OUT/'fused_normalize_parity.json',dict(passed=True,rows=rows))


if __name__=='__main__':main()
