"""Read-only size/throughput probe of full averages at a saved production update.

Reads selected compressed regret frames, never changes the source checkpoint.
The generated sums are one new own-reach-weighted averaging observation.
"""
import argparse
import gc
import json
import time
from pathlib import Path
import torch
import triton as tr
import triton.language as tl
from scripts.pbs_six_common import OUT, atomic
from scripts.pbs_six_frozen_game import frozen_game
from scripts.pbs_direct_checkpoint import DirectCheckpoint
from scripts.pbs_gpu_state import GPUStateCodec, RegretFrame
from scripts.pbs_stream_engine import Arena, StreamEngine, partition_batches
from scripts.pbs_partition_reference import HalfPassEngine
from scripts.pbs_large_tree import LargeTree


@tr.jit
def increment(P, R, Parents, Out, START, SIZE:tl.constexpr,
              E:tl.constexpr, N:tl.constexpr, H:tl.constexpr, B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);ok=i<SIZE;j=i+START
    hand=j%H;edge=(j//H)%E;batch=j//(E*H)
    node=tl.load(Parents+edge,ok,0)
    tl.store(Out+i,tl.load(P+j,ok,0.)*tl.load(R+(batch*N+node)*H+hand,ok,0.),ok)


@tr.jit
def latent_increment(Reg, R, Nodes, Out, START, SIZE:tl.constexpr,
                     C:tl.constexpr, L:tl.constexpr, N:tl.constexpr,H:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);ok=i<SIZE;j=i+START
    hand=j%H;choice=(j//H)%C;leaf=j//(C*H);batch=leaf//L
    node=tl.load(Nodes+leaf%L,ok,0)
    mass=tl.full((B,),0.,tl.float32)
    for c in range(C):mass+=tl.load(Reg+leaf*C*H+c*H+hand,ok,0.)
    p=tl.where(mass>1e-30,tl.load(Reg+j,ok,0.)/tl.maximum(mass,1e-30),1./C)
    tl.store(Out+i,p*tl.load(R+(batch*N+node)*H+hand,ok,0.),ok)


@torch.no_grad()
def main(a):
    torch.set_num_threads(8)
    folder=OUT/a.source
    pointer=json.loads((folder/'restart/LATEST.json').read_text())
    checkpoint=folder/'restart'/pointer['generation']
    meta=json.loads((checkpoint/'manifest.json').read_text())
    reader=DirectCheckpoint(folder/'restart',identity=meta['identity'])
    reader.latest()
    state=torch.load(checkpoint/'solver.pt',map_location='cpu',weights_only=False)
    d,t,_,net,_,_=frozen_game(folder,69);h=len(d)
    plans=partition_batches(69,1200000,64)
    top=HalfPassEngine(LargeTree(69,-1,0,d.device,2,[]),d,t,net=net,graph=False)
    x=d.new_full((1,h),1/h);top.compile(x,x)
    for p,saved in zip(top.p,state['upper']['p']):p.copy_(saved)
    reach=top.reaches(top.p,*top.ones)
    prefixes=[r[:,top.tree.boundary].clone() for r in reach]
    locations={top.tree.masks[n]:i for i,n in enumerate(top.tree.boundary.cpu().tolist())}
    decoder=GPUStateCodec('ANS','fixed12',hands=h)
    encoder=GPUStateCodec('LZ4' if a.algorithm=='BITMAP' else a.algorithm,'f32',hands=h,host_mode='pageable')
    if a.sparse:
        from scripts.pbs_online_average import SparseFloatCodec
        sparse=SparseFloatCodec(a.chunk,max_gib=2,algorithm=a.algorithm)
    rows=[];scratch=torch.empty(a.chunk,device='cuda')
    with (checkpoint/'frames.bin').open('rb',buffering=0) as f:
        for pi in a.plans:
            start=time.perf_counter();plan=plans[pi]
            arena=Arena([plan],h);e=StreamEngine(arena,d,t,net,plan['second'],plan['batch'])
            e.activate()
            entry=next(z for z in meta['frames'] if z['key']==pi)
            for name,z in [('reg0',e.reg[0]),('reg1',e.reg[1]),('choice',e.choice_reg),('response',e.response_reg)]:
                v=entry['arrays'][name]
                if v is None:z.zero_();continue
                payload,_=reader._read_tensor(f,v['payload'],None);scale=None
                if v['scale'] is not None:scale,_=reader._read_tensor(f,v['scale'],None)
                frame=RegretFrame(payload,scale,v['numel'],tuple(v['shape']),v['precision'],raw12=v['raw12'],split12=v['split12'])
                decoder.load(frame,z,name)
                del frame,payload,scale
            for s in (0,1):e.normalize(e.reg[s],s,out=e.p[s]);e.ones[s].fill_(1)
            ii=torch.tensor([locations[m] for m in plan['histories']],device='cuda')
            own=[p[:,ii].squeeze(0) for p in prefixes]
            r=e.reaches(e.p,*e.ones)
            for s in (0,1):r[s].mul_(own[s][:,None])
            if a.accumulate:
                from scripts.pbs_online_average import OnlineAverage
                import cProfile,pstats
                avg=OnlineAverage(0,chunk=a.chunk,max_gib=4,algorithm=a.algorithm)
                for iteration in range(a.accumulate):
                    profiler=cProfile.Profile();profiler.enable();tick=time.perf_counter()
                    avg.record(pi,e,own,[x,x],iteration);avg.finish(iteration+1)
                    profiler.disable()
                    print(json.dumps(dict(stage='accumulate',plan=pi,iteration=iteration,seconds=time.perf_counter()-tick,gib=avg.bytes/2**30)),flush=True)
                    dest=OUT/a.tag;dest.mkdir(parents=True,exist_ok=True)
                    with (dest/f'profile_{pi}_{iteration}.txt').open('w') as output:
                        pstats.Stats(profiler,stream=output).sort_stats('cumulative').print_stats(40)
                del avg,e,arena,r
                gc.collect();torch.cuda.empty_cache();continue
            arrays=[]
            for name,z,seat,latent in [('p0',e.p[0],0,False),('p1',e.p[1],1,False),('choice',e.choice_reg,0,True),('response',e.response_reg,1,True)]:
                nonzero=0;packed=0;shuffled=0;seconds=0.;maxval=0.
                for begin in range(0,z.numel(),a.chunk):
                    size=min(a.chunk,z.numel()-begin);out=scratch[:size]
                    tick=time.perf_counter()
                    if latent:
                        latent_increment[(tr.cdiv(size,256),)](z,r[seat],e.tree.boundary,out,begin,size,z.shape[1],len(e.tree.boundary),e.tree.n,h,256)
                    else:
                        increment[(tr.cdiv(size,256),)](z,r[seat],e.tree.parents[seat],out,begin,size,z.shape[1],e.tree.n,h,256)
                    frame=sparse.save(out) if a.sparse else encoder.save(out,'reg0',e.counter)
                    packed+=0 if frame is None else frame.bytes
                    nonzero+=int(torch.count_nonzero(out));maxval=max(maxval,float(out.max()))
                    if a.sparse:
                        decoded=sparse.load(frame,size)
                        assert torch.equal(out,decoded),'Sparse codec is not lossless'
                        if frame is not None:sparse.codec.pool.release(frame.payload_slot)
                    if a.shuffle:
                        b=out.view(torch.uint8).view(-1,4).T.contiguous().reshape(-1).view(torch.float32)
                        sf=encoder.save(b,'reg0',e.counter);shuffled+=sf.bytes
                        del sf,b
                    seconds+=time.perf_counter()-tick
                    del frame
                arrays.append(dict(name=name,elements=z.numel(),nonzero=nonzero,packed_bytes=packed,shuffled_bytes=shuffled,seconds=seconds,max=maxval))
            row=dict(plan=pi,second=plan['second'],batch=plan['batch'],arrays=arrays,seconds=time.perf_counter()-start)
            rows.append(row);print(json.dumps(row),flush=True)
            atomic(OUT/a.tag/'probe.json',dict(update=state['iteration'],rows=rows))
            del e,arena,r
            decoder.buffers.clear();decoder.load_gpu=None
            gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',default='production_uniform6_fixed10m_20261130')
    p.add_argument('--tag',default='online_average_probe_20261130');p.add_argument('--plans',type=int,nargs='+',default=[0,17,45,83,120,164])
    p.add_argument('--chunk',type=int,default=4*2**20);p.add_argument('--shuffle',action='store_true')
    p.add_argument('--algorithm',default='ANS');p.add_argument('--sparse',action='store_true')
    p.add_argument('--accumulate',type=int,default=0);main(p.parse_args())
