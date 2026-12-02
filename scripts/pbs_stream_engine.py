"""One reusable GPU workspace for many independently stored public suffixes.

Graphs share an arena and must execute sequentially. Topology metadata is copied
as one contiguous buffer when switching shapes. Histories share topology and
scratch space only; the caller loads their distinct regret state and reaches.
"""
from math import comb, prod
from types import SimpleNamespace
import numpy as np
import torch
from scripts.pbs_partition_reference import HalfPassEngine
from scripts.pbs_combinatorial_tree import CombinatorialTree


def uniform_counts(remaining,depth=4):
    depth=min(depth,remaining)
    nodes=sum(comb(remaining,j) for j in range(depth+1))
    frontier=comb(remaining-1,depth) if remaining>depth else 0
    edges=[0,0]
    for j in range(depth):edges[j%2]+=comb(remaining,j)+comb(remaining,j+1)
    edges[depth%2]+=comb(remaining-1,depth-1) if depth else 1
    return nodes,frontier,edges


def partition_batches(k=69,target_nodes=900000,max_batch=32):
    plans=[]
    for second in range(1,k-1):
        n,l,edges=uniform_counts(k-second-1)
        batch=min(second,max_batch,max(1,target_nodes//n))
        # All prefixes within a batch end at the same second claim.
        for first in range(0,second,batch):
            histories=[(1<<i)|(1<<second) for i in range(first,min(second,first+batch))]
            plans.append(dict(second=second,histories=histories,batch=len(histories),nodes=n,leaves=l,edges=edges))
    return plans


class Arena:
    def __init__(self,plans,h,device='cuda',leaf_rows=16384,averages=False,pin_metadata=False):
        self.h,self.device,self.leaf_rows=h,torch.device(device),leaf_rows
        self.averages=averages
        self.pin_metadata=pin_metadata
        self.buffers={};self.pool=torch.cuda.graph_pool_handle()
        b=max(p['batch'] for p in plans)
        n=max(p['batch']*p['nodes'] for p in plans)
        l=max(p['batch']*p['leaves'] for p in plans)
        e=[max(p['batch']*p['edges'][s] for p in plans) for s in (0,1)]
        caps={**{f'{a}{s}':e[s]*h for a in ('reg','p') for s in (0,1)},
              **{a:n*h for a in ('reach0','reach1','value')},'choice':l*3*h,'response':l*2*h,
              **{f'{a}{s}':b*h for a in ('root','prefix','ones','value_sum','output') for s in (0,1)},
              'counter':1,'average_counter':1,'dummy':1,'gadget':b*2*h,'leaf_input':5*leaf_rows*h,'leaf_output':5*leaf_rows*h}
        if averages:caps.update(sum0=e[0]*h,sum1=e[1]*h,choice_sum=l*3*h,response_sum=l*2*h)
        for name,size in caps.items():self.buffers[name]=torch.empty(size,device=device,dtype=torch.float32)
        if max(caps.values())>=2**31:raise MemoryError('Partition hand-expanded indexing exceeds int32; use smaller batches')
        # Integer metadata has no hand/batch expansion except leaf row indices.
        meta=max(sum(p['edges'])*48+p['nodes']*40 for p in plans)+l*3
        self.buffers['metadata']=torch.empty(meta,device=device,dtype=torch.int32)
        self.capacities=caps
        self.payoffs=None;self.call_payoffs=None

    def view(self,name,shape):
        z=self.buffers[name];n=prod(shape)
        if n>z.numel():raise MemoryError(f'Arena {name}: need {n}, capacity {z.numel()}')
        return z[:n].view(shape)

    @property
    def bytes(self):return sum(x.numel()*x.element_size() for x in self.buffers.values())


class StreamEngine(HalfPassEngine):
    """Constructor omits unused neural services, policy sums and duplicate state."""
    collect_average=False
    fast_readonly=False
    stable_math=False

    def mm(self,a,b):
        if not self.stable_math:return super().mm(a,b)
        from scripts.pbs_game_matmul import game_bmm
        shape=(*a.shape[:-1],b.shape[-1])
        aa=a.reshape(1,-1,a.shape[-1]);out=a.new_empty(1,aa.shape[1],b.shape[-1])
        game_bmm(aa,b[None],out,(32,64,32,4))
        return out.reshape(shape)

    def __init__(self,arena,d,truth,net,last,batch=1,*,depth=4,game_matmul_config=None):
        self.arena,self.d,self.truth,self.batch=arena,d,truth,batch
        self.hands=tuple(d.shape);h=len(d)
        cpu=CombinatorialTree(truth.shape[-1],last,0,'cpu',depth)
        metadata=[];offset=0
        def ids(value):
            nonlocal offset
            value=torch.as_tensor(value,dtype=torch.int32).reshape(-1).contiguous()
            begin=offset;offset+=value.numel()
            if offset>arena.buffers['metadata'].numel():raise MemoryError('Topology arena overflow')
            metadata.append(value)
            return arena.buffers['metadata'][begin:offset]
        tree=SimpleNamespace(**{key:getattr(cpu,key) for key in ('k','last','actor','base_depth','extensions','masks','n','e','depth')})
        tree.device=d.device
        for name in ('lasts','actors','parent','child','column','boundary','degrees','offsets','local'):
            setattr(tree,name,ids(getattr(cpu,name)))
        for name in ('seat_edges','parents','anchor','decision_nodes','decision_parent'):
            setattr(tree,name,[ids(z) for z in getattr(cpu,name)])
        tree.levels=[];self.groups=[];self.norm_groups=[];self.level_maps=[];self.backup_maps=[]
        for s in (0,1):
            nodes=cpu.decision_nodes[s];starts=cpu.local[cpu.offsets[nodes]];degrees=cpu.degrees[nodes]
            self.groups.append((ids(starts),ids(degrees),int(degrees.max()) if len(degrees) else 1))
            buckets=[];limit=1
            while limit<=max(1,int(degrees.max()) if len(degrees) else 1)*2:
                ii=torch.where((degrees<=limit)&(degrees>limit//2))[0]
                if len(ii):buckets.append((ids(starts[ii]),ids(degrees[ii]),limit))
                limit*=2
            self.norm_groups.append(buckets)
        for level in cpu.levels:
            rr=level['raises'];nodes=level['active_nodes'];parts=[]
            self.level_maps.append(tuple(ids(z) for z in (cpu.parent[rr],cpu.child[rr],level['raise_local'])))
            for claim,edges in level['calls']:
                parents=cpu.parent[edges]
                parts.append((claim,ids(parents),ids(torch.searchsorted(nodes,parents)),ids(cpu.local[edges])))
            degrees=cpu.degrees[nodes];degree=int(degrees.max()) if len(nodes) else 1
            buckets=[];limit=1;max_width=1<<(degree-1).bit_length()
            while limit<=max_width:
                ii=torch.where((degrees<=limit)&(degrees>(limit//2)))[0]
                if len(ii):buckets.append((ids(nodes[ii]),ids(ii),limit))
                limit*=2
            self.backup_maps.append((ids(nodes),parts,degree,buckets,ids(torch.arange(len(nodes)))))
            tree.levels.append(dict(actor=level['actor']))
        self.tree=tree
        self.p=[arena.view(f'p{s}',(batch,len(cpu.seat_edges[s]),h)) for s in (0,1)]
        self.reg=[arena.view(f'reg{s}',p.shape) for s,p in enumerate(self.p)]
        self.workspace=[arena.view(name,(batch,cpu.n,h)) for name in ('reach0','reach1','value')]
        self.choice_reg=arena.view('choice',(batch*len(cpu.boundary),3,h))
        self.response_reg=arena.view('response',(batch*len(cpu.boundary),2,h))
        dummy=arena.view('dummy',(1,));self.sums=[dummy,dummy];self.choice_sum=dummy;self.response_sum=dummy
        self.collect_average=arena.averages
        if self.collect_average:
            self.sums=[arena.view(f'sum{s}',p.shape) for s,p in enumerate(self.p)]
            self.choice_sum=arena.view('choice_sum',self.choice_reg.shape)
            self.response_sum=arena.view('response_sum',self.response_reg.shape)
        self.base=[arena.view(f'root{s}',(batch,h)) for s in (0,1)];self.x,self.y=self.base
        self.prefix=[arena.view(f'prefix{s}',(batch,h)) for s in (0,1)]
        self.ones=[arena.view(f'ones{s}',(batch,h)) for s in (0,1)]
        self.value_sum=[arena.view(f'value_sum{s}',(batch,h)) for s in (0,1)]
        self.counter=arena.view('counter',())
        self.average_counter=arena.view('average_counter',())
        # All shapes share the same exact CALL payoffs. A full copy per graph
        # template costs ~16 MiB; hundreds of grown child shapes otherwise
        # accumulate several GiB of completely identical GPU tensors.
        if arena.call_payoffs is None:arena.call_payoffs=(2*truth.permute(2,0,1)-1)*d[None]
        self.u=arena.call_payoffs
        self.protected=None;self.gadget_reg=self.gadget_p=self.gadget_sum=arena.view('gadget',(batch,2,h))
        self.optout=self.gadget_p[:,0]
        self.fused=True;self.inline_regret=True;self.updating=False;self.learned=False;self.fresh=True;self.refresh=1
        self.graphs={};self.graph_requested=True;self.graph=None;self._choice_p=None
        self.leaf=None;self.leaf_workspace=None;self.packed_groups=[]
        self.leaf_rows=arena.leaf_rows;self.game_matmul_config=game_matmul_config
        self.response_workspace=[arena.view(name,(5*arena.leaf_rows*h,)) for name in ('leaf_input','leaf_output')]
        if arena.payoffs is None:
            arena.payoffs=[]
            for claim in range(truth.shape[-1]):
                m=net.experts[claim].detach()*d
                matrices=torch.cat(((net.call_utility[claim]*d)[None],m.reshape(4,h,h)),0).contiguous()
                arena.payoffs.append((matrices.transpose(1,2).contiguous(),matrices))
        self.choice_leaf=SimpleNamespace(groups=[]);self.response_packed=[];self.response_groups=[]
        lasts=cpu.lasts[cpu.boundary].expand(batch,-1).reshape(-1)
        for claim in lasts.unique().tolist():
            index=ids(torch.where(lasts==claim)[0]);self.choice_leaf.groups.append((index,None,None))
            self.response_packed.append(arena.payoffs[claim]);self.response_groups.append(arena.payoffs[claim][1])
        self.metadata=torch.cat(metadata)
        if arena.pin_metadata:self.metadata=self.metadata.pin_memory()
        self.outputs=[None,None]

    def normalize(self,z,seat,*,out=None):
        from scripts.pbs_large_choice import _normalize,tr
        if out is None:out=torch.empty_like(z)
        tile=getattr(self,'normalize_tile',128)
        for starts,degrees,width in self.norm_groups[seat]:
            _normalize[(len(starts),len(z),tr.cdiv(z.shape[-1],tile))](
                z,out,starts,degrees,z.shape[1],z.shape[2],len(starts),width,tile,enable_fp_fusion=False)
        return out

    def leaves(self,reaches,seat,*,initial_values=None,best_response=False):
        if self.fast_readonly and not self.updating and best_response and initial_values is not None:
            from scripts.pbs_readonly_leaf import br_leaves
            br_leaves(self,reaches,seat,initial_values);return None
        return super().leaves(reaches,seat,initial_values=initial_values,best_response=best_response)

    def scratch_reaches(self,p,x,y):
        """Borrow arena reach buffers until the next reach/solver operation."""
        previous=self.updating;self.updating=True
        try:return self.reaches(p,x,y)
        finally:self.updating=previous

    def activate(self):
        self.arena.buffers['metadata'][:len(self.metadata)].copy_(self.metadata,non_blocking=self.metadata.is_pinned())
        for z in self.ones:z.fill_(1)

    @torch.no_grad()
    def clear_state(self):
        self.counter.zero_();self.average_counter.zero_()
        for z in [*self.reg,self.choice_reg,self.response_reg,*self.value_sum]:z.zero_()
        if self.collect_average:
            for z in [*self.sums,self.choice_sum,self.response_sum]:z.zero_()
        for s in (0,1):self.normalize(self.reg[s],s,out=self.p[s])

    @torch.no_grad()
    def compile_halves(self):
        self.activate()
        for s in (0,1):self.base[s].fill_(1/self.hands[s]);self.prefix[s].fill_(1)
        self.clear_state()
        for seat in (0,1):self.half_pass(seat,self.base,self.prefix)
        torch.cuda.synchronize();self.clear_state()
        for seat in (0,1):
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,pool=None if getattr(self,'private_graphs',False) else self.arena.pool):
                self.outputs[seat]=self.half_pass(seat,self.base,self.prefix)
            self.graphs[seat]=graph
        self.clear_state()

    @torch.no_grad()
    def run_half(self,seat,roots,prefix,iteration,*,average=True):
        self.counter.fill_(iteration)
        self.average_counter.fill_(iteration if average else -1)
        for dst,src in zip(self.base,roots):dst.copy_(src)
        for dst,src in zip(self.prefix,prefix):dst.copy_(src)
        self.graphs[seat].replay()
        return self.outputs[seat]
