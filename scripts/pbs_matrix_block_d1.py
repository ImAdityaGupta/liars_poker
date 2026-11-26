"""Own-D1 adapter for the frozen CALL/M block policy.

Integrate every current-block CFR iterate. Eight independent past-block draws
approximate hidden carried beliefs. No scoring seed, hand or draw enters queries.
"""
from collections import OrderedDict, defaultdict
import gc
import time
import numpy as np
import torch

from scripts.pbs_general_block_response import GeneralPopulation, Packet, Topology
from scripts.pbs_matrix_blocks import MatrixBlockSearch, MatrixBlockTree, MatrixBlockEngine, MatrixBlockRows


def pack_rows(tree, values, edges=None):
    """Export bounded chunks of global edges without a giant GPU index tensor."""
    ee=list(range(tree.e)) if edges is None else list(edges)
    out=torch.empty(len(values[0]),len(ee),values[0].shape[-1],dtype=values[0].dtype)
    device=values[0].device
    parents=tree.parent.to(device);actors_all=tree.actors.to(device);local=tree.local.to(device)
    for start in range(0,len(ee),4096):
        ids=torch.tensor(ee[start:start+4096],device=device,dtype=torch.long)
        actors=actors_all[parents[ids]]
        for seat in (0,1):
            selected=torch.where(actors==seat)[0]
            if len(selected):out[:,start+selected.cpu()]=values[seat][:,local[ids[selected]]].cpu()
    return out


class MatrixD1Search(MatrixBlockSearch):
    """Same policy engine, with reusable topology and bounded CUDA workspaces."""
    def __init__(self,*args,canonical_batch=8,**kwargs):
        super().__init__(*args,**kwargs)
        self.canonical_batch=canonical_batch
        self.trees={};self.topologies={};self.engines=OrderedDict()

    def tree(self,last,actor):
        key=last,actor
        if key not in self.trees:
            self.trees[key]=MatrixBlockTree(self.t.shape[-1],last,actor,self.d.device,self.depth(last))
        return self.trees[key]

    def topology(self,last,actor):
        key=last,actor
        if key not in self.topologies:self.topologies[key]=Topology(self.tree(last,actor))
        return self.topologies[key]

    def engine(self,last,actor,batch):
        key=last,actor,batch
        if key not in self.engines:
            # Opening is never retained alongside descendant solves.
            while len(self.engines)>=3:
                _,old=self.engines.popitem(last=False);old.close();del old
            self.engines[key]=MatrixBlockEngine(self.tree(last,actor),self.d,self.t,batch,
                net=self.net,graph=self.graph and last>=0,leaf_chunk=self.leaf_chunk)
        self.engines.move_to_end(key)
        return self.engines[key]

    def clear(self):
        for e in self.engines.values():e.close()
        self.engines.clear();gc.collect()


@torch.no_grad()
def observe_matrix(search,last,actor,x,y,draws,*,edges=None,moments=True,log=None):
    """Exact current-block moments and separate requested private draws."""
    began=time.perf_counter();T=search.budget(last)
    draws=torch.as_tensor(draws,dtype=torch.long).cpu()
    assert len(draws)==len(x) and bool(((draws>=1)&(draws<=T)).all())
    tr=search.tree(last,actor);ee=list(range(tr.e)) if edges is None else list(edges)
    real=len(x)
    physical=1 if last<0 else max(real,search.canonical_batch or real)
    if physical>real:
        x=torch.cat((x,x[-1:].expand(physical-real,-1)))
        y=torch.cat((y,y[-1:].expand(physical-real,-1)))
    sampled=torch.empty(real,len(ee),len(search.d),dtype=search.d.dtype)
    belief=torch.empty_like(sampled)
    e=search.engine(last,actor,len(x))
    requests={int(it):torch.where(draws==it)[0] for it in draws.unique()}
    def consume(it,ids,p,b):
        src=ids.to(search.d.device)
        sampled[ids]=pack_rows(tr,tuple(v[src] for v in p),ee)
        belief[ids]=pack_rows(tr,tuple(v[src] for v in b),ee)
    e.stream(x.to(search.d.device),y.to(search.d.device),T if moments else int(draws.max()),
        requests,consume,raw_beliefs=True,log=log)
    mean=pack_rows(tr,tuple(v[:real] for v in e.sums),ee)/(T*(T+1)/2) if moments else torch.empty(real,0,len(search.d))
    return Packet(search.topology(last,actor),mean,sampled,belief,tuple(ee),time.perf_counter()-began,True)


class MatrixPopulation(GeneralPopulation):
    """Batched full-block row prefetch: tiny later blocks are solved once."""
    def __init__(self,*args,cache_gib=3,**kwargs):
        super().__init__(*args,**kwargs)
        self.row_lru=OrderedDict();self.cache_bytes=int(cache_gib*2**30)
        self.belief_cache={}

    def plan(self,root,p):
        key=(root,None if root==0 else p)
        if key not in self.plans:
            self.plans[key]=(self.search.topology(root.bit_length()-1,root.bit_count()%2),None)
        return self.plans[key]

    def fill(self,needs):
        groups=defaultdict(list)
        for (root,p),edges in needs.items():
            if not root:continue
            cache=self.rowcache.setdefault((root,p),{})
            if set(edges)<=cache.keys():continue
            topo,_=self.plan(root,p)
            # All canonical non-opening blocks fit this bounded full-row cache.
            assert topo.e*self.h*12 < 64*2**20
            groups[root.bit_length()-1,root.bit_count()%2].append((root,p))
        for (last,actor),items in groups.items():
            for begin in range(0,len(items),self.batch):
                part=items[begin:begin+self.batch]
                x,y=(torch.cat([self.states[key][s] for key in part]) for s in (0,1))
                draws=torch.tensor([self.draw(*key) for key in part])
                packet=observe_matrix(self.search,last,actor,x,y,draws,log=self.log)
                for i,key in enumerate(part):
                    # Clone per root so eviction actually releases unused batch rows.
                    arrays=[v[i].clone() for v in (packet.mean,packet.sampled,packet.belief)]
                    self.rowcache[key]={e:tuple(a[j] for a in arrays) for j,e in enumerate(packet.edges)}
                    self.row_lru[key]=sum(v.numel()*v.element_size() for v in arrays)
                    self.row_lru.move_to_end(key)
                self.observations+=1;self.unique_rows+=len(part);self.seconds+=packet.seconds
                self.log(kind='matrix_d1_query',last=last,actor=actor,batch=len(part),
                    seconds=packet.seconds,updates=self.search.budget(last),edges=len(packet.edges),
                    observations=self.observations)
        size=sum(self.row_lru.values())
        for key in list(self.row_lru):
            if size<=self.cache_bytes:break
            if key in needs:continue
            size-=self.row_lru.pop(key);self.rowcache.pop(key,None)
            for token in [t for t in self.belief_cache if t[:2]==key]:del self.belief_cache[token]

    def rows(self,root,p,edges):
        if root==0:return super().rows(root,p,edges)
        cache=self.rowcache[root,p];topo,_=self.plan(root,p)
        result=[torch.stack([cache[e][j] for e in edges]) for j in range(3)]
        for i,e in enumerate(edges):
            node=int(topo.parent[e]);token=root,p,node
            if token not in self.belief_cache:
                ee=topo.outgoing(node)
                raw=torch.stack([cache[z][2] for z in ee])[None].to(self.search.d.device)
                mass=raw.sum(1,keepdim=True)
                self.belief_cache[token]=torch.where(mass>0,raw/mass.clamp_min(torch.finfo(raw.dtype).tiny),1/len(ee))[0].cpu()
            result[2][i]=self.belief_cache[token][e-int(topo.offset[node])]
        return tuple(result)


class MatrixScoringRows:
    """Original played rows, with efficient three-ply prefix checkpoints."""
    def __init__(self,tree,p,b,topology):
        self.source=MatrixBlockRows(tree,p,b,raw_beliefs=True)
        self.topo=topology;self.tree=tree

    def at(self,root,history):
        node,_,boundary=self.topo.route(root,history)
        if boundary is not None:return None
        cc,p,b=self.source.rows(node)
        return cc.cpu().numpy(),p,b

    def remaining(self,root,history):
        node,_,boundary=self.topo.route(root,history)
        if boundary is not None:return {}
        result={};pending=[(history,node)]
        while pending:
            hid,node=pending.pop()
            if not self.source.degree[node]:continue
            cc,p,b=self.source.rows(node)
            result[hid]=(cc.cpu().numpy(),p.cpu().clone(),b.cpu().clone())
            for edge in self.topo.outgoing(node):
                column=int(self.topo.column[edge]);child=self.source.children[edge]
                if column and child>=0:pending.append((hid|(1<<(column-1)),child))
        return result


class MatrixPacketRows:
    """Normalize saved belief rows on the same device as the played policy."""
    def __init__(self,packet,device):self.packet,self.device=packet,device

    def at(self,root,history):
        topo=self.packet.topology;node,_,boundary=topo.route(root,history)
        if boundary is not None:return None
        ee=topo.outgoing(node)
        p=self.packet.sampled[:,ee].to(self.device)
        b=self.packet.belief[:,ee].to(self.device);mass=b.sum(1,keepdim=True)
        b=torch.where(mass>0,b/mass.clamp_min(torch.finfo(b.dtype).tiny),1/len(ee))
        return topo.column[ee],p,b
