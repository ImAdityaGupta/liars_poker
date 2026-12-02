"""Test whether allowing FMA fusion fixes the custom GEMM throughput deficit."""
import torch
import triton as tr
from scripts.pbs_game_matmul import _batched
from scripts.benchmark_pbs_game_matmul import bench
from scripts.pbs_six_common import OUT,atomic,event


@torch.no_grad()
def main():
    torch.set_num_threads(4);torch.manual_seed(161609);torch.set_float32_matmul_precision('highest')
    rows=[]
    for n in (4096,16384,65536):
        a=torch.rand(5,n,246,device='cuda');b=torch.randn(5,246,246,device='cuda')*.001
        expected=torch.bmm(a,b);out=torch.empty_like(expected);base=bench(lambda:torch.bmm(a,b,out=out),30)
        for cfg in ((32,64,32,4,2),(64,128,32,4,2),(128,128,64,8,2),(128,128,64,8,1)):
            bm,bn,bk,warps,stages=cfg
            for fusion in (False,True):
                def calc():
                    return _batched[(tr.cdiv(n,bm),tr.cdiv(246,bn),5)](a,b,out,n,246,246,*a.stride(),*b.stride(),bm,bn,bk,
                        num_warps=warps,num_stages=stages,enable_fp_fusion=fusion)
                kernel=calc();torch.cuda.synchronize();err=float((out-expected).abs().max())
                torch.testing.assert_close(out,expected,atol=2e-7,rtol=2e-4)
                seconds=bench(calc,30)
                row=dict(rows=n,config=cfg,fusion=fusion,seconds=seconds,baseline=base,speedup=base/seconds,
                         max_error=err,registers=kernel.n_regs,spills=kernel.n_spills,shared=kernel.metadata.shared)
                rows.append(row);event(stage='h100_fusion',**row)
        atomic(OUT/'h100_fusion.json',rows)


if __name__=='__main__':main()
