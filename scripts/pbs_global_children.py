"""Batch independent selected children across all parent partitions.

Cache individual path probabilities after storage quantization. Child updates
then precede all parent updates in a global half-pass, with identical reaches,
original child quantization groups and per-player alternating update order.
"""
from collections import defaultdict
from math import comb
import time
import torch
import triton as tr
import triton.language as tl
from scripts.pbs_child_batching import frame_view
from scripts.pbs_child_pages import ChildPages


@tr.jit
def _gather(P,Cache,Batch,Actions,Base,Seat:tl.constexpr,H:tl.constexpr,E,COUNT,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);ok=i<COUNT*2*H
    hand=i%H;step=i//H%2;row=i//(2*H)
    batch=tl.load(Batch+row,ok,0);action=tl.load(Actions+row*2+step,ok,0)
    p=tl.load(P+(batch*E+action)*H+hand,ok,0.)
    tl.store(Cache+((Base+row)*4+Seat*2+step)*H+hand,p,ok)


@tr.jit
def _capture(P,Scale,Cache,Batch,Starts,Degrees,Actions,Ids,Base,Seat:tl.constexpr,Step:tl.constexpr,
             H:tl.constexpr,E,N,A:tl.constexpr,BH:tl.constexpr):
    row=tl.load(Ids+tl.program_id(0));h=tl.program_id(1)*BH+tl.arange(0,BH)
    a=tl.arange(0,A);batch=tl.load(Batch+row)
    first=tl.load(Starts+row*2+Step);degree=tl.load(Degrees+row*2+Step)
    chosen=tl.load(Actions+row*2+Step)-first
    off=(batch*E+first+a[:,None])*H+h[None,:]
    valid=(a[:,None]<degree)&(h[None,:]<H)
    lo=tl.load(P+off,valid,0).to(tl.uint32);hi=tl.load(P+N+off//2,valid,0).to(tl.uint32)
    q=(lo|(((hi>>((off%2)*4))&15)<<8)).to(tl.float32)
    scale=tl.load(Scale+off//256,valid,0.)
    value=tl.div_rn(q,tl.full((),4095,tl.float32))*scale;value=tl.where(q==4095,scale,value)
    mass=tl.sum(value,0)
    p=tl.where(mass[None,:]>0,value/tl.maximum(mass[None,:],1.17549435e-38),1./degree)
    picked=tl.sum(tl.where(a[:,None]==chosen,p,0.),0)
    tl.store(Cache+((Base+row)*4+Seat*2+Step)*H+h,picked,h<H)


@tr.jit
def _incoming(Cache,Prefix0,Prefix1,PrefixIndex,X,Y,ROWS,H:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);ok=i<ROWS*H;row=i//H;hand=i%H
    prefix=tl.load(PrefixIndex+row,ok,0)
    x=tl.load(Prefix0+prefix*H+hand,ok,0.);y=tl.load(Prefix1+prefix*H+hand,ok,0.)
    x=x*tl.load(Cache+(row*4)*H+hand,ok,0.)
    x=x*tl.load(Cache+(row*4+1)*H+hand,ok,0.)
    y=y*tl.load(Cache+(row*4+2)*H+hand,ok,0.)
    y=y*tl.load(Cache+(row*4+3)*H+hand,ok,0.)
    tl.store(X+i,x,ok);tl.store(Y+i,y,ok)


@tr.jit
def _bundle_roots(X,Y,PriorX,PriorY,Ids,RootX,RootY,PrefixX,PrefixY,Counter,AverageCounter,
                  Iteration,ROWS,CAPACITY,H:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);row=i//H;hand=i%H
    src=tl.load(Ids+row,row<ROWS,0)
    x=tl.load(X+src*H+hand,row<ROWS,0.);y=tl.load(Y+src*H+hand,row<ROWS,0.)
    px=tl.load(PriorX+hand,i<CAPACITY*H,0.);py=tl.load(PriorY+hand,i<CAPACITY*H,0.)
    tl.store(PrefixX+i,x,i<CAPACITY*H);tl.store(PrefixY+i,y,i<CAPACITY*H)
    tl.store(RootX+i,x*px,i<CAPACITY*H);tl.store(RootY+i,y*py,i<CAPACITY*H)
    if tl.program_id(0)==0:
        tl.store(Counter,Iteration);tl.store(AverageCounter,Iteration)


class GlobalChildren:
    def __init__(self,stream):
        self.stream=stream;self.overlay=stream.overlay;self.meta={};self.offsets={};prefix=[];at=0
        self.ready=None;h=len(stream.d)
        for pi,items in self.overlay.parent_items.items():
            if not items:continue
            self.offsets[pi]=(at,at+len(items));at+=len(items)
            plan=stream.plans[pi]
            positions=plan['positions'].cpu().tolist()
            prefix.extend(positions[v['batch']] for v in items)
        self.prob=stream.d.new_empty(at,4,h)
        self.incoming=[stream.d.new_empty(at,h) for _ in (0,1)]
        self.values=[stream.d.new_empty(at,h) for _ in (0,1)]
        self.prefix_index=torch.tensor(prefix,device=stream.d.device,dtype=torch.int32)
        self.pages=ChildPages(stream.store);self.bundles=[]
        by_last=defaultdict(list)
        for pi,groups in self.overlay.groups.items():
            if not groups:continue
            base=self.offsets[pi][0]
            for group in groups:
                copy=dict(group);copy['global_slots']=group['slots']+base
                by_last[group['second']].append(copy)
        for last,groups in sorted(by_last.items()):
            limit=min(self.overlay.max_batch,max(1,self.overlay.target_nodes//groups[0]['nodes']))
            pending=[];count=0;part=0
            for group in groups:
                if pending and count+group['batch']>limit:
                    self.bundles.append((last,part,limit,pending));part+=1;pending=[];count=0
                pending.append(group);count+=group['batch']
            if pending:self.bundles.append((last,part,limit,pending))
        self.bundle_indices=[torch.cat([g['global_slots'] for g in bundle]) for _,_,_,bundle in self.bundles]
        self.initialize()
        stream.store.quantized_observer=self.capture

    @torch.no_grad()
    def initialize(self):
        stream=self.stream;h=len(stream.d)
        begun=last_event=time.perf_counter()
        for pi,items in self.overlay.parent_items.items():
            if not items:continue
            plan=stream.plans[pi];e=stream.engine(plan);tree=e.tree;remaining=tree.k-tree.last-1
            if tree.base_depth!=4 or tree.actor!=0:raise ValueError('Global children requires four-ply P1 parent suffixes')
            offsets=[sum(comb(remaining,j) for j in range(depth)) for depth in range(4)]
            nodes=[];within=[];degrees=[]
            for item in items:
                mask=int(item['history'])>>(tree.last+1)
                claims=[j for j in range(remaining) if mask>>j&1]
                if len(claims)!=4:raise ValueError('Selected child is not at the four-action parent frontier')
                nodes.append([offsets[depth]+sum(comb(c,j+1) for j,c in enumerate(claims[:depth])) for depth in range(4)])
                within.append([c-(claims[depth-1] if depth else -1) for depth,c in enumerate(claims)])
                degrees.append([remaining-(claims[depth-1] if depth else -1) for depth in range(4)])
            n=torch.tensor(nodes,device=stream.d.device,dtype=torch.int64)
            w=torch.tensor(within,device=stream.d.device,dtype=torch.int64)
            starts=tree.local[tree.offsets[n].long()]
            actions=tree.local[tree.offsets[n].long()+w]
            batches=torch.tensor([v['batch'] for v in items],device=stream.d.device,dtype=torch.int32)
            deg=torch.tensor(degrees,device=stream.d.device,dtype=torch.int32)
            meta=[]
            for seat in (0,1):
                ss=starts[:,seat::2].contiguous();aa=actions[:,seat::2].contiguous();dd=deg[:,seat::2].contiguous();buckets=[]
                for step in (0,1):
                    for width in (1,2,4,8,16,32,64,128):
                        ids=torch.where((dd[:,step]>width//2)&(dd[:,step]<=width))[0].to(torch.int32)
                        if len(ids):buckets.append((step,width,ids))
                meta.append((batches,ss,dd,aa,buckets))
            self.meta[pi]=meta
            base=self.offsets[pi][0]
            if getattr(stream,'_restored_child_prob',None) is None:
                stream.store.load(pi,e)
                for seat in (0,1):
                    _gather[(tr.cdiv(len(items)*2*h,256),)](e.p[seat],self.prob,batches,meta[seat][3],
                        base,seat,h,e.p[seat].shape[1],len(items),256)
            if stream.progress and time.perf_counter()-last_event>15:
                last_event=time.perf_counter()
                stream.progress(stage='global_child_cache',parent=pi+1,parents=len(stream.plans),
                    seconds=last_event-begun,update=stream.iteration)
        restored=getattr(stream,'_restored_child_prob',None)
        if restored is not None:
            if tuple(restored.shape)!=tuple(self.prob.shape):raise ValueError('Restored path cache layout differs')
            self.prob.copy_(restored);stream._restored_child_prob=None
        torch.cuda.synchronize()
        # Initialization used synchronous loads. Live parent passes prefetch;
        # keeping both compressed input buffers wastes scarce GPU headroom.
        if stream.store.prefetcher is not None:stream.codec.load_gpu=None

    def capture(self,key,name,z,packed,scale):
        if key not in self.meta or name not in ('reg0','reg1'):return
        seat=int(name[-1]);batches,starts,degrees,actions,buckets=self.meta[key][seat]
        base=self.offsets[key][0];h=len(self.stream.d)
        for step,width,ids in buckets:
            _capture[(len(ids),tr.cdiv(h,128))](packed,scale,self.prob,batches,starts,degrees,actions,ids,
                base,seat,step,h,z.shape[1],z.numel(),width,128,enable_fp_fusion=False)

    @torch.no_grad()
    def prepare(self,seat,prefix,priors,iteration):
        rows=len(self.prob);h=len(self.stream.d);overlay=self.overlay
        begun=last_event=time.perf_counter()
        avg=self.stream.online_average
        if avg is not None and not avg.children:
            for last,part,limit,bundle in self.bundles:
                offset=0
                for group in bundle:
                    parent=group['key'][1]
                    for j,slot in enumerate(group['slots'].cpu().tolist()):
                        history=str(self.overlay.parent_items[parent][slot]['history'])
                        avg.children[history]=dict(key=('global',last,part),row=offset+j,last=last)
                    offset+=group['batch']
        if avg is not None and (not self.stream.merge_children or getattr(self.stream,'fast_global_roots',False)):
            raise ValueError('Online average requires the validated merged-child path')
        _incoming[(tr.cdiv(rows*h,256),)](self.prob,*prefix,self.prefix_index,*self.incoming,rows,h,256,enable_fp_fusion=False)
        if not getattr(self.stream,'merge_children',False):
            # Retain each original cuBLAS matrix shape and reduction schedule.
            # A single support readback and half-pass completion fence remove
            # parent-local stalls without changing floating-point arithmetic.
            from scripts.pbs_child_batching import prepare_batched
            support=torch.any(self.incoming[1-seat]*priors[1-seat]!=0,dim=-1).cpu().numpy()
            overlay.defer_parent_fence=True
            try:
                for pi,(begin,end) in self.offsets.items():
                    overlay.precomputed_support=support[begin:end]
                    prepare_batched(overlay,pi,seat,[z[begin:end] for z in self.incoming],priors,
                                    iteration,self.values[seat][begin:end],None,True)
            finally:
                torch.cuda.current_stream().synchronize()
                overlay.precomputed_support=None;overlay.defer_parent_fence=False
            self.ready=(seat,iteration)
            return
        for bundle_index,(last,part,limit,bundle) in enumerate(self.bundles):
            batch=sum(g['batch'] for g in bundle)
            # One private graph geometry per last claim, including the tail
            # bundle. Fixed contractions are row-independent, so zero-reach
            # padding preserves arithmetic while avoiding shape-cache churn.
            capacity=limit
            child=overlay.engine(dict(second=last,batch=capacity))
            if capacity>batch:
                for z in child.reg:z[batch:].zero_()
                leaves=len(child.tree.boundary)
                child.choice_reg[batch*leaves:].zero_();child.response_reg[batch*leaves:].zero_()
            paged=self.pages.begin(('global',last,part),bundle)
            views=[];offset=0
            if paged:self.pages.load_bundle(bundle,child)
            else:
                for group in bundle:
                    view=frame_view(child,offset,group['batch']);self.stream.store.load_view(group['key'],view)
                    views.append(view);offset+=group['batch']
            for s in (0,1):child.normalize(child.reg[s],s,out=child.p[s])
            indices=self.bundle_indices[bundle_index]
            if getattr(self.stream,'fast_global_roots',False):
                _bundle_roots[(tr.cdiv(capacity*h,256),)](*self.incoming,*priors,indices,
                    *child.base,*child.prefix,child.counter,child.average_counter,iteration,batch,capacity,h,256,
                    enable_fp_fusion=False)
                child.graphs[seat].replay();result=child.outputs[seat]
            else:
                own=[z[indices] for z in self.incoming]
                if capacity>batch:
                    padded=[z.new_zeros(capacity,h) for z in own]
                    for dst,src in zip(padded,own):dst[:batch].copy_(src)
                    own=padded
                roots=[z*p for z,p in zip(own,priors)]
                if seat==0 and self.stream.online_average is not None:
                    self.stream.online_average.record(('global',last,part),child,own,priors,self.stream.iteration)
                result=child.run_half(seat,roots,own,iteration)
            self.values[seat][indices]=result[:batch]
            if paged:
                self.pages.save_bundle(bundle,child,seat);self.pages.finish(seat,defer=True)
            else:
                for group,view in zip(bundle,views):self.stream.store.save_half(group['key'],view,seat,defer_sync=True)
            if self.stream.progress and time.perf_counter()-last_event>15:
                last_event=time.perf_counter()
                self.stream.progress(stage='global_child_half',seat=seat,bundle=bundle_index+1,
                    bundles=len(self.bundles),update=self.stream.iteration,seconds=last_event-begun)
        torch.cuda.current_stream().synchronize()
        self.ready=(seat,iteration)

    def parent_values(self,parent,seat,iteration,destination):
        if self.ready!=(seat,iteration):raise RuntimeError('Global children have not been updated for this half-pass')
        start,end=self.offsets[parent];destination[:end-start].copy_(self.values[seat][start:end])
