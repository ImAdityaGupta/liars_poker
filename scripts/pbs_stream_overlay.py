"""Two-ply child batches attached to selected uniform-six frontiers.

The children are part of the same CFR game. They receive unnormalized incoming
reaches, update before their parent in each global half-pass, and replace the
parent's latent value. No independent subgame solve or gadget is introduced.
"""
from collections import defaultdict
import torch
import triton as tr
import triton.language as tl
from scripts.pbs_stream_engine import Arena,StreamEngine,uniform_counts


@tr.jit
def _replace(V,Indices,Values,Count,H:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);row=i//H;hand=i%H
    ok=(row<tl.load(Count))&(row<CAP)
    index=tl.load(Indices+row,ok,0)
    val=tl.load(Values+i,ok,0.)
    tl.store(V+index*H+hand,val,ok)


class OverlayBuffers:
    def __init__(self,capacity,h,device):
        self.capacity=capacity;self.h=h
        self.indices=torch.zeros(capacity,device=device,dtype=torch.int64)
        self.count=torch.zeros((),device=device,dtype=torch.int32)
        self.values=[torch.zeros(capacity,h,device=device) for _ in (0,1)]

    def replace(self,v,seat):
        _replace[(tr.cdiv(self.capacity*self.h,256),)](v,self.indices,self.values[seat],self.count,
                                                   self.h,self.capacity,256)


class OverlayParent(StreamEngine):
    def __init__(self,*args,overlay_buffers,**kwargs):
        self.overlay_buffers=overlay_buffers
        super().__init__(*args,**kwargs)

    def _fused_leaves(self,reaches,seat,value):
        super()._fused_leaves(reaches,seat,value)
        self.overlay_buffers.replace(value,seat)

    def compile_halves(self):
        self.overlay_buffers.count.zero_()
        return super().compile_halves()


class OverlayManager:
    def __init__(self,d,truth,net,parents,expansions,store,*,max_batch=128,target_nodes=200000,
                 leaf_rows=16384,game_matmul_config=None,average_store=None,arena=None,engines=None):
        self.d,self.truth,self.net=d,truth,net
        self.parents,self.store=parents,store
        self.config=game_matmul_config
        self.average_store=average_store
        self.batch_children=True
        self.pad_children=True
        self.bulk_support=False
        self.fence_per_bundle=True
        self.fast_readonly=False
        self.fast_paths=False
        self.coalesced_children=False
        self.graph_children=False
        self.fast_cf=False
        self.stable_math=False
        self.private_graphs=False
        self.child_pages=None
        self.global_children=None
        self.pin_metadata=False
        self.max_graph_shapes=512
        self.max_batch,self.target_nodes=max_batch,target_nodes
        self.expansions=[];self.parent_items=defaultdict(list);self.seen=set();self.generation=0
        self.groups=defaultdict(list);self.indices={};self.added_edges=0
        self.buffers=OverlayBuffers(1,len(d),d.device)
        plans=[]
        for last in range(5,truth.shape[-1]-1):
            n,l,edges=uniform_counts(truth.shape[-1]-last-1,2)
            plans.append(dict(second=last,batch=min(max_batch,max(1,target_nodes//n)),nodes=n,leaves=l,edges=edges))
        self.arena_plans=plans;self.leaf_rows=leaf_rows
        self.arena=arena if arena is not None else (
            Arena(plans,len(d),device=d.device,leaf_rows=leaf_rows,averages=average_store is not None) if plans else None)
        self.engines={} if engines is None else engines;self.active=None
        self.extend(expansions)
          
    def extend(self,expansions,activate_iteration=0):
        """Append immutable child batches; old rows and rounding identities stay put."""
        if not expansions:return
        new=defaultdict(list)
        for item in expansions:
            key=(int(item['plan']),int(item['batch']),int(item['leaf']))
            if key in self.seen:raise ValueError('Duplicate frontier expansion')
            item={**item,'activate_iteration':activate_iteration}
            self.seen.add(key);self.expansions.append(item)
            parent=key[0];slot=len(self.parent_items[parent]);self.parent_items[parent].append(item)
            new[parent].append((slot,item));self.indices.pop(parent,None)
        for parent,items in new.items():
            by_last=defaultdict(list)
            for slot,item in items:by_last[int(item['last'])].append((slot,item))
            for last,rows in sorted(by_last.items()):
                n,l,edges=uniform_counts(self.truth.shape[-1]-last-1,2)
                size=min(self.max_batch,max(1,self.target_nodes//n))
                for begin in range(0,len(rows),size):
                    part=rows[begin:begin+size]
                    group=dict(second=last,batch=len(part),nodes=n,leaves=l,edges=edges,
                               slots=torch.tensor([v[0] for v in part],device=self.d.device),
                               slots_cpu=[v[0] for v in part],
                               key=('child',parent,last,self.generation,begin),activate_iteration=activate_iteration)
                    self.groups[parent].append(group);self.added_edges+=group['batch']*sum(edges)
        self.generation+=1
        cap=max((len(x) for x in self.parent_items.values()),default=1)
        if cap>self.buffers.capacity:
            # Small spare capacity avoids rebuilding every parent CUDA graph
            # whenever one more frontier is selected. Kernels mask by count.
            reserved=2*(1<<(cap-1).bit_length())
            self.buffers=OverlayBuffers(reserved,len(self.d),self.d.device)

    def engine(self,group):
        if self.arena is None:self.arena=Arena(self.arena_plans,len(self.d),device=self.d.device,
                                             leaf_rows=self.leaf_rows,averages=self.average_store is not None,pin_metadata=self.pin_metadata)
        key=(group['second'],group['batch'],self.stable_math,self.private_graphs)
        if key not in self.engines:
            while len(self.engines)>=self.max_graph_shapes:
                oldest=next(iter(self.engines));retired=self.engines.pop(oldest)
                retired.graphs.clear()
                if self.active is retired:self.active=None
                del retired
            e=StreamEngine(self.arena,self.d,self.truth,self.net,*key[:2],depth=2,
                           game_matmul_config=(32,64,32,4) if self.stable_math else self.config)
            e.fast_readonly=self.fast_readonly
            e.fast_cf=self.fast_cf
            e.stable_math=self.stable_math;e.private_graphs=self.private_graphs
            # Composite replay records the actual half-pass itself. Building
            # two unused child graphs (plus their warmup updates) for every
            # historical batch shape is pure setup work in that path.
            if getattr(self,'replay_inline',False):e.activate()
            else:e.compile_halves()
            self.engines[key]=e;self.active=e
        e=self.engines.pop(key);self.engines[key]=e
        if self.active is not e:e.activate();self.active=e
        return e

    def release_gpu(self):
        # Page frames remain owned by RegretStore. Their GPU decode maps and
        # captured pointers must not keep the retired child arena alive.
        if self.child_pages is not None:
            torch.cuda.synchronize()
            self.child_pages=None
        if hasattr(self,'selected_paths'):self.selected_paths.clear()
        for e in self.engines.values():e.graphs.clear()
        self.engines.clear();self.active=None;self.arena=None

    @torch.no_grad()
    def prepare(self,parent_index,parent,seat,prefix,priors,iteration,*,global_iteration=None,average=True):
        items=self.parent_items.get(parent_index,[])
        active=len(items) if global_iteration is None else sum(v['activate_iteration']<=global_iteration for v in items)
        self.buffers.count.fill_(active)
        if not active:return
        if parent_index not in self.indices:
            batch=torch.tensor([v['batch'] for v in items],device=self.d.device)
            leaf=torch.tensor([v['leaf'] for v in items],device=self.d.device)
            nodes=parent.tree.boundary[leaf].clone()
            lasts=parent.tree.lasts[nodes].cpu().tolist()
            if lasts!=[v['last'] for v in items]:raise ValueError('Expansion claim disagrees with topology')
            self.indices[parent_index]=(batch,nodes)
        batch,nodes=self.indices[parent_index]
        self.buffers.indices[:len(items)].copy_(batch*parent.tree.n+nodes)
        if self.global_children is not None:
            if global_iteration is not None or self.average_store is not None:
                raise ValueError('Global child batching is only for live non-averaging opening half-passes')
            self.global_children.parent_values(parent_index,seat,iteration,self.buffers.values[seat])
            return
        if self.fast_paths:
            from scripts.pbs_selected_reaches import selected_reaches
            incoming=selected_reaches(self,parent_index,parent,prefix)
        else:
            r=parent.scratch_reaches(parent.p,*prefix)
            incoming=[z[batch,nodes].clone() for z in r]
        values=self.buffers.values[seat]
        if self.batch_children:
            from scripts.pbs_child_batching import prepare_batched
            return prepare_batched(self,parent_index,seat,incoming,priors,iteration,values,global_iteration,average)
        for group in self.groups[parent_index]:
            if global_iteration is not None and group['activate_iteration']>global_iteration:continue
            ii=group['slots'];own=[z[ii] for z in incoming]
            roots=[z*p for z,p in zip(own,priors)]
            if self.average_store is None and not bool(torch.any(roots[1-seat])):
                values[ii]=0;continue
            child=self.engine(group);self.store.load(group['key'],child)
            if seat==0 and self.average_store is not None:self.average_store.load(group['key'],child)
            result=child.run_half(seat,roots,own,iteration,average=average)
            values[ii]=result
            self.store.save_half(group['key'],child,seat)
            if seat==0 and self.average_store is not None:self.average_store.save(group['key'],child)

    def load_child(self,group):
        child=self.engine(group);self.store.load(group['key'],child)
        return child
