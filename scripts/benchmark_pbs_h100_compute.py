"""Bounded H100 kernel/parent sweep; run with no other GPU job active."""
import argparse
import gc
import time
import torch
from torch.profiler import profile, ProfilerActivity
from scripts.pbs_six_common import OUT, atomic, event
from scripts.pbs_six_frozen_game import frozen_game
from scripts.pbs_stream_engine import Arena, StreamEngine, uniform_counts
from scripts.pbs_game_matmul import game_bmm
from scripts.benchmark_pbs_game_matmul import bench


@torch.no_grad()
def main(a):
    folder=OUT/a.tag;folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(8);torch.manual_seed(161605)
    torch.set_float32_matmul_precision('highest')
    configs=[(32,64,32,4),(64,64,32,4),(64,64,64,4),(64,128,32,4),
             (128,64,32,4),(128,64,64,4),(128,128,32,8),(64,128,64,8),(128,128,64,8),
             (64,256,64,8),(128,256,64,8),(256,128,32,8),(128,128,64,8,3),(64,128,32,4,3)]
    micro=[]
    for n in (1024,4096,16384,65536):
        x=torch.rand(5,n,246,device='cuda');m=torch.randn(5,246,246,device='cuda')*.001
        expected=torch.bmm(x,m);out=torch.empty_like(expected)
        base=bench(lambda:torch.bmm(x,m,out=out),30)
        for cfg in configs:
            try:game_bmm(x,m,out,cfg);torch.cuda.synchronize()
            except Exception as exc:
                if 'out of resource' not in str(exc).lower():raise
                event(stage='h100_matmul_infeasible',rows=n,config=cfg,error=str(exc));continue
            err=float((out-expected).abs().max())
            torch.testing.assert_close(out,expected,atol=2e-7,rtol=2e-4)
            seconds=bench(lambda:game_bmm(x,m,out,cfg),30)
            row=dict(rows=n,config=cfg,seconds=seconds,baseline=base,speedup=base/seconds,max_error=err)
            micro.append(row);event(stage='h100_matmul',**row)
        atomic(folder/'matmul.json',micro)
        del x,m,expected,out;gc.collect();torch.cuda.empty_cache()
    # The actor uses only two distinct continuation reach vectors. One block
    # matrix computes their two summed action values without four output arrays.
    joined=[]
    for n in (4096,16384,65536):
        x=torch.rand(5,n,246,device='cuda');x[3].copy_(x[1]);x[4].copy_(x[2])
        m=torch.randn(5,246,246,device='cuda')*.001;expected=torch.bmm(x,m)
        inp=torch.cat((x[1],x[2]),dim=1)[None]
        bank=torch.cat((torch.cat((m[1],m[3]),dim=1),torch.cat((m[2],m[4]),dim=1)),dim=0)[None]
        q=torch.empty(1,n,492,device='cuda');call=torch.empty(1,n,246,device='cuda')
        target=torch.cat((expected[1]+expected[2],expected[3]+expected[4]),dim=1)[None]
        out=torch.empty_like(expected)
        base=bench(lambda:torch.bmm(x,m,out=out),30)
        for cfg in [None,*configs]:
            def calc():
                if cfg is None:
                    torch.bmm(inp,bank,out=q);torch.bmm(x[:1],m[:1],out=call)
                else:
                    game_bmm(inp,bank,q,cfg);game_bmm(x[:1],m[:1],call,cfg)
            try:calc();torch.cuda.synchronize()
            except Exception as exc:
                if 'out of resource' not in str(exc).lower():raise
                event(stage='h100_joined_infeasible',rows=n,config=cfg,error=str(exc));continue
            err=float((q-target).abs().max())
            torch.testing.assert_close(q,target,atol=3e-7,rtol=3e-4)
            sec=bench(calc,30);row=dict(rows=n,config=cfg,seconds=sec,baseline=base,speedup=base/sec,max_error=err)
            joined.append(row);event(stage='h100_joined_matmul',**row)
        atomic(folder/'joined_matmul.json',joined)
        del x,m,expected,inp,bank,q,call,target,out;gc.collect();torch.cuda.empty_cache()
    best=min((r for r in micro if r['rows']==16384),key=lambda r:r['seconds'])['config']
    d,t,c,net,_,_=frozen_game(OUT/'benchmark_full10m_topology',69)
    n,l,edges=uniform_counts(68-a.second)
    rows=[]
    variants=[(16384,None,a.batch),(16384,best,a.batch),(4096,best,a.batch),
              (65536,best,a.batch),(65536,None,a.batch),
              (16384,best,1),(16384,best,4),(16384,best,8)]
    for leaf_rows,cfg,batch in variants:
        plan=dict(second=a.second,batch=batch,nodes=n,leaves=l,edges=edges)
        arena=Arena([plan],len(d),leaf_rows=leaf_rows)
        e=StreamEngine(arena,d,t,net,a.second,batch,game_matmul_config=cfg);e.fast_cf=True
        roots=[d.new_full((batch,len(d)),1/len(d)) for _ in (0,1)]
        prefix=[torch.ones_like(z) for z in roots]
        start=time.perf_counter();e.compile_halves();compile_seconds=time.perf_counter()-start
        for i in range(6):
            for s in (0,1):
                e.normalize(e.reg[s],s,out=e.p[s]);e.run_half(s,roots,prefix,i)
        torch.cuda.synchronize()
        times=[]
        for i in range(6,12):
            begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            begin.record()
            for s in (0,1):
                e.normalize(e.reg[s],s,out=e.p[s]);e.run_half(s,roots,prefix,i)
            end.record();end.synchronize();times.append(begin.elapsed_time(end)/1000)
        row=dict(leaf_rows=leaf_rows,config=cfg,seconds=sum(times)/len(times),times=times,
                 batch=batch,per_history=sum(times)/len(times)/batch,
                 compile_seconds=compile_seconds,arena_gib=arena.bytes/2**30)
        rows.append(row)
        atomic(folder/'parent.json',[r for r in rows if r['batch']==a.batch])
        atomic(folder/'parent_batches.json',rows)
        event(stage='h100_parent',**row)
        if cfg is None and leaf_rows==16384:
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
                for s in (0,1):
                    e.normalize(e.reg[s],s,out=e.p[s]);e.run_half(s,roots,prefix,12)
                torch.cuda.synchronize()
            (folder/'parent_profile.txt').write_text(prof.key_averages().table(sort_by='self_device_time_total',row_limit=45))
        e.graphs.clear();del e,arena;gc.collect();torch.cuda.empty_cache()
    atomic(folder/'complete.json',dict(passed=True,best_matmul=best,parent=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='h100_compute_v1')
    p.add_argument('--second',type=int,default=12);p.add_argument('--batch',type=int,default=2)
    main(p.parse_args())
