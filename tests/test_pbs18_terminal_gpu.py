"""Check fused updates against the separately tested tensor CFR arithmetic."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import pytest
import torch

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


def test_fused_backup_and_regret_update_with_sparse_ranges():
    import triton
    from scripts.pbs18_core import Tree,game18,normalize
    from scripts.pbs18_terminal_gpu import _back
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(450)
    d,t,_=game18('cuda')
    for actor in (0,1):
        tree=Tree(d,t,11,actor);b=4;n,e,h=tree.n,tree.e,tree.h
        x=normalize(torch.rand(b,h,device='cuda'));y=normalize(torch.rand_like(x))
        x[0,:5]=0;x=normalize(x);y[1,3:]=0;y=normalize(y)
        x[2]=0;x[2,0]=1;y[3]=0;y[3,-1]=1
        for seat in (0,1):
            reg=torch.rand(b,e,h,device='cuda')*.01+.001
            p=tree.normalize_strategy(reg);r=tree.reaches(p,x,y)
            expected_v,q=tree.backup(p,r)
            mask=(tree.actors[tree.parent]==seat).nonzero().flatten()
            expected_reg=reg.clone()
            expected_reg[:,mask]=(reg[:,mask]+q[seat][:,mask]-expected_v[seat][:,tree.parent[mask]]).clamp_min(0)
            expected_p=tree.normalize_strategy(expected_reg)
            u=((2*t-1)*d[:,:,None]).permute(2,0,1).contiguous();v=torch.zeros(b,n,h,device='cuda')
            for level in reversed(tree.levels):
                nodes=level['nodes']
                for last in tree.lasts[nodes].unique().tolist():
                    chosen=nodes[tree.lasts[nodes]==last];start=int(chosen[0]);count=len(chosen);degree=18-last
                    _back[(triton.cdiv(b*count*h,128),)](p,reg,v,r[1-seat],u,tree.offsets,tree.child,
                        n,e,h,start,count,b,degree,last,level['actor'],seat,128,triton.next_power_of_2(degree),16,
                        enable_fp_fusion=False)
            torch.testing.assert_close(v,expected_v[seat],atol=2e-8,rtol=2e-5)
            torch.testing.assert_close(reg,expected_reg,atol=2e-8,rtol=2e-5)
            torch.testing.assert_close(p,expected_p,atol=2e-6,rtol=2e-5)


def test_fused_graph_and_eager_same_sparse_solve():
    from scripts.pbs18_core import Tree,game18
    from scripts.pbs18_terminal_gpu import solve_terminal
    from scripts.run_pbs18_iterative import broad_ranges
    d,t,_=game18('cuda');tree=Tree(d,t,12,1);x,y=broad_ranges(5,452)
    a=solve_terminal(tree,x.cuda(),y.cuda(),updates=32,graph=False)
    b=solve_terminal(tree,x.cuda(),y.cuda(),updates=32,graph=True)
    torch.testing.assert_close(a['policy'],b['policy'],atol=0,rtol=0)
    for s in (0,1):torch.testing.assert_close(a['br_values'][s],b['br_values'][s],atol=0,rtol=0)
