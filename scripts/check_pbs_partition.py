"""Monolithic versus partitioned alternating CFR+, all states, both seats."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import time
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_partition_reference import PartitionReference,mapped_state
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_continuation_game_engine import ContinuationGameBank,ContinuationGameEngine


@torch.no_grad()
def main(a):
    assert torch.cuda.is_available(),'Do not run this engineering gate on CPU'
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True);torch.manual_seed(291129)
    device='cuda';h=7;k=9
    d=torch.rand(h,h,device=device);d=(d+d.T)/2;d/=d.sum()
    truth=torch.rand(h,h,k,device=device)>.5
    truth=(truth|truth.transpose(0,1)).float()
    experts=torch.rand(k,2,2,h,h,device=device)*2-1
    net=ContinuationGameBank(d,truth,experts)
    rows=[]
    for depth in (4,6):
        for actor in (0,1):
            # Nonuniform and non-normalized roots expose lost CF scaling.
            x=torch.rand(1,h,device=device)*.3;y=torch.rand(1,h,device=device)*.2
            x[0,0]=0;y[0,1]=0
            tree=LargeTree(k,-1,actor,device,depth,[])
            full=ContinuationGameEngine(tree,d,truth,net=net,graph=False);full.compile(x,y)
            part=PartitionReference(d,truth,net,depth,x,y,actor=actor)
            for stop in a.updates:
                begin=time.perf_counter();count=stop-int(full.counter)
                full.advance(count);part.advance(count);torch.cuda.synchronize()
                worst={};bad=[]
                state=mapped_state(part,full)
                for name,v,w in state:
                    error=float((v-w).abs().max()) if v.numel() else 0.
                    kind=name.split(':')[1]
                    worst[kind]=max(worst.get(kind,0.),error)
                    # Reassociating reach products perturbs near-zero regrets;
                    # their normalized current policy can amplify that error.
                    # Raw accumulators and the played average are checked too.
                    atol=2e-3 if kind.startswith('p') else 2e-6
                    if 'sum' in kind:atol*=stop*(stop+1)/2
                    if not torch.allclose(v,w,atol=atol,rtol=2e-4):bad.append((name,error))
                averages=[]
                for history,e in [(0,part.top)]+[(h,e) for _,h,e in part.parts]:
                    pp=e.average()
                    for seat in (0,1):
                        z=e.sums[seat]
                        # Validate averaging locally against mapped full sums,
                        # using the same local normalization topology.
                        source=next(w for name,v,w in state
                                    if name==f'{history}:sums{seat}')
                        expected=e.normalize(source,seat)
                        err=float((pp[seat]-expected).abs().max()) if source.numel() else 0.
                        averages.append(err)
                        if err>1e-4:bad.append((f'{history}:average{seat}',err))
                row=dict(depth=depth,actor=actor,updates=stop,seconds=time.perf_counter()-begin,worst=worst,
                         max_average_error=max(averages),bad=bad[:10])
                rows.append(row);atomic(OUT/'partition_parity.json',dict(rows=rows,passed=not bad))
                event(stage='partition_parity',**row)
                assert not bad, f'Partition mismatch: {bad[:5]}'
            part.close();full.close();del part,full,tree;gc.collect();torch.cuda.empty_cache()
    event(stage='partition_parity_passed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--updates',type=int,nargs='+',default=[1,8,32,128]);main(p.parse_args())
