"""Validate lossless GPU transport and reproducible storage quantization."""
import torch
import argparse
from scripts.pbs_gpu_state import GPUStateCodec
from scripts.pbs_six_common import OUT,atomic,event


@torch.no_grad()
def main(host_mode='staged'):
    torch.set_num_threads(1);torch.manual_seed(291129)
    z=torch.rand(7,3,246,device='cuda')*1e-9;z[z<5e-10]=0
    step=torch.tensor(47.,device='cuda');rows=[]
    for precision in ('f32','nearest','stochastic','fixed12','fixed10','rowhalf'):
        codec=GPUStateCodec(precision=precision,host_mode=host_mode)
        frame=codec.save(z,'choice',step);restored=torch.empty_like(z);codec.load(frame,restored,'choice')
        if precision=='f32':assert torch.equal(restored,z)
        else:
            half=codec.half(z,'choice');expected=z.clone();half.roundtrip(expected,step)
            assert torch.equal(expected,restored)
        second=codec.save(z,'choice',step)
        repeated=torch.empty_like(z);codec.load(second,repeated,'choice')
        assert torch.equal(repeated,restored)
        if precision!='f32':
            unchanged=restored.clone();half=codec.half(unchanged,'choice')
            for _ in range(100):
                step.add_(1);half.roundtrip(unchanged,step)
            assert torch.equal(unchanged,restored),'Unchanged state drifted under storage roundtrips'
        row=dict(precision=precision,bytes=frame.bytes,max_error=float((z-restored).abs().max()))
        rows.append(row);event(stage='gpu_state_roundtrip',**row)
    atomic(OUT/'gpu_state_parity.json',dict(passed=True,rows=rows))
    zero=torch.zeros(1024*1024,device='cuda')
    codec=GPUStateCodec(precision='f32')
    packed=codec.save(zero,'reg0',step)
    assert packed.payload.numel()<zero.numel()*4//50,'Stored capacity instead of compressed used bytes'
    codec.load(packed,zero,'reg0');assert torch.count_nonzero(zero)==0
    event(stage='gpu_state_compressed_extent',raw_bytes=zero.numel()*4,stored_bytes=packed.bytes)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--host-mode',default='staged');main(p.parse_args().host_mode)
