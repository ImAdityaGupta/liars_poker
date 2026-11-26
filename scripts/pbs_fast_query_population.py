"""Numerically matched query scheduling and bounded policy-row prefetching.

Preserves target budgets, each private draw, all block boundaries and the
original HALF0 batch grouping. No attacker receives a scoring private draw.
"""
from collections import OrderedDict, defaultdict
import gc
import hashlib
import time
import torch
from scripts.pbs_general_block_response import GeneralPopulation, clear
from scripts.pbs_query_workspaces import UniformWorkspace, GSGWorkspace, execute


def prefetch_edges(topo, required, hands, cap=8192):
    """Fetch all small blocks, otherwise the first three decision levels."""
    required=set(required)
    # 64 MiB per particle at most for an entire block; larger blocks get a
    # bounded prefix, in addition to the rows actually needed by this query.
    if topo.e*hands*12 <= 64*2**20:
        return list(range(topo.e))
    count=0
    for node,mask in enumerate(topo.masks):
        if mask.bit_count()>=3 or not topo.degree[node]:continue
        edges=topo.outgoing(node)
        if count+len(edges)>cap:continue
        required.update(edges);count+=len(edges)
    return sorted(required)


class FastPopulation(GeneralPopulation):
    def configure_fast(self, *, width=4, prefetch=True, reuse_leaf=True, cache_gib=4):
        self.fast_width=width;self.fast_prefetch=prefetch;self.fast_reuse_leaf=reuse_leaf
        self.fast_limit=int(cache_gib*2**30);self.fast_lru=OrderedDict();self.fast_slots={}
        self.fast_prefetch_cache={};self.fast_hits=0;self.fast_misses=0

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.configure_fast()

    def trim(self,protected):
        # Conservatively count shared views multiple times. Eviction only loses
        # speed: a missing row is recomputed by the same deterministic solve.
        for key in list(self.fast_lru):
            if key not in self.rowcache:del self.fast_lru[key]
        size=sum(self.fast_lru.values())
        for key in list(self.fast_lru):
            if size<=self.fast_limit:break
            if key in protected:continue
            size-=self.fast_lru.pop(key);self.rowcache.pop(key,None)

    def fill(self,needs):
        expanded={};groups=defaultdict(list)
        for (root,p),edges in needs.items():
            if not root:continue
            cache=self.rowcache.setdefault((root,p),{})
            fresh=set(edges)-cache.keys()
            if not fresh:
                self.fast_hits+=1
                if (root,p) in self.fast_lru:self.fast_lru.move_to_end((root,p))
                continue
            self.fast_misses+=1
            topo,extensions=self.plan(root,p)
            if self.fast_prefetch:
                token=(root,tuple(extensions or ()))
                if token not in self.fast_prefetch_cache:
                    self.fast_prefetch_cache[token]=prefetch_edges(topo,(),self.h)
                fresh.update(self.fast_prefetch_cache[token])
            fresh=sorted(fresh-cache.keys());expanded[root,p]=fresh
            x,y,_=self.states[root,p]
            key=(root.bit_length()-1,root.bit_count()%2)
            if self.gsg:
                key+=(hashlib.sha256(x.numpy().tobytes()+y.numpy().tobytes()).hexdigest(),tuple(extensions))
            groups[key].append((root,p,fresh))
        if not expanded:return
        # HALF0 already has an effective, separately validated tensor batch path.
        # Only export additional rows; never change its batch shape or grouping.
        if not self.gsg and getattr(self.search,'precision','highest')!='high':
            super().fill(expanded)
        else:
            tasks=[]
            for key,items in groups.items():
                if self.gsg:tasks.append((key,items))
                else:tasks.extend((key,[item]) for item in items)  # A011 batch1.
            width=1 if self.gsg else self.fast_width
            for start in range(0,len(tasks),width):
                wave=tasks[start:start+width];work=[];uses=defaultdict(int)
                began=time.perf_counter()
                try:
                    for key,part in wave:
                        last,actor=key[:2];r,p,_=part[0]
                        x,y,_=self.states[r,p];x=x.to(self.search.d.device);y=y.to(self.search.d.device)
                        edges=sorted({e for _,_,ee in part for e in ee})
                        draws=torch.tensor([self.draw(r,p) for r,p,_ in part])
                        if self.gsg:
                            w=GSGWorkspace(self.search,r,x,y,extensions=self.plan(r,p)[1],reuse_leaf=self.fast_reuse_leaf)
                        else:
                            slotkey=(last,actor);idx=uses[slotkey];uses[slotkey]+=1
                            slots=self.fast_slots.setdefault(slotkey,[])
                            if idx==len(slots):slots.append(UniformWorkspace(self.search,last,actor,x,y))
                            w=slots[idx]
                        work.append((w,x,y,draws,edges))
                    packets,solve_seconds=execute(work,concurrent=len(work)>1)
                    elapsed=time.perf_counter()-began
                    for (key,part),packet in zip(wave,packets):
                        lookup=dict(zip(packet.edges,range(len(packet.edges))))
                        for i,(r,p,fresh) in enumerate(part):
                            cache=self.rowcache[r,p]
                            for e in fresh:
                                j=lookup[e]
                                cache[e]=(packet.mean[0,j],packet.sampled[i,j],packet.belief[i,j])
                        self.observations+=1;self.unique_rows+=len(part)
                    self.seconds+=elapsed
                    self.log(kind='query_wave_done',queries=len(wave),seconds=elapsed,solve_seconds=solve_seconds,
                             prefetched_rows=sum(len(p.edges) for p in packets),cache_hits=self.fast_hits,cache_misses=self.fast_misses,
                             roots=[str(part[0][0]) for _,part in wave])
                finally:
                    work.clear()
                    if self.gsg:
                        # A workspace's CUDA graph retains sizeable buffers.
                        if 'w' in locals():del w
                        clear(self.search);gc.collect()
                # Keep a small collection of A011 workspaces. Each numerical
                # shape is independent; a cache miss just repeats preparation.
                if len(self.fast_slots)>4:
                    keep={key[:2] for key,_ in wave}
                    for key in list(self.fast_slots):
                        if key not in keep:del self.fast_slots[key]
        for key in expanded:
            self.fast_lru[key]=len(self.rowcache[key])*self.h*12
            self.fast_lru.move_to_end(key)
        self.trim(set(needs))


def upgrade_live(generators, *, width=4):
    """Swap scheduling only, retaining every existing bank, state and cache."""
    changed=[]
    for g in generators:
        local=g.gi_frame.f_locals
        for attacker in local.get('attackers',[]):
            pop=attacker.population
            pop.__class__=FastPopulation
            pop.configure_fast(width=width)
            changed.append(dict(target=local['tag'],seat=pop.seat,cached_blocks=len(pop.rowcache)))
    return changed
