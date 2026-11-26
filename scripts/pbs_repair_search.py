"""Isolated GSG ablations; frozen published agents are not modified.

The learned branch uses the original full-hand A011 feature/value model. Public
beliefs are padded back to that indexing after optional hand compression. The
scoring posterior is deliberately absent from every search API.
"""
import gc
import math
import threading
import time
import torch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs_rectangular_search import compact_root
from scripts.pbs_gsg_search import GSGSearch, GSGEngine, GSGTree, edge_count, select_growth
from scripts.pbs_cfr_avg_numerics import linear_cfr_avg_difference
from scripts.pbs_recursive_growth import synchronize


class _SampledBlockReady(Exception):
    """Unwind the unused update after copying its pre-update strategy."""


_WARMUP_STREAMS = {}


def _warmup_stream(device):
    # cuBLAS workspaces are cached per handle/stream. Repeated Stream() calls
    # cycle through many streams and retain a large workspace on each one.
    # These solves are sequential; reuse one side stream per thread/device.
    key=(torch.device(device).index,threading.get_ident())
    if key not in _WARMUP_STREAMS:
        _WARMUP_STREAMS[key]=torch.cuda.Stream(device=device)
    return _WARMUP_STREAMS[key]


@torch.no_grad()
def restrict_root(d, truth, x, y, budget, support='original', defender=0):
    if support == 'original':
        return compact_root(d, truth, x, y, budget)
    if support not in ('full', 'protect_opponent'):
        raise ValueError(support)
    _, _, _, _, old = compact_root(d, truth, x, y, budget)
    ids = [old['p1'], old['p2']]
    for s in (0, 1):
        if support == 'full' or s != defender:
            ids[s] = torch.arange(d.shape[s], device=d.device)
    a, b = ids
    joint = x.double()[:, :, None] * d.double()[None] * y.double()[:, None, :]
    retained = joint[:, a][:, :, b].sum((1, 2)) / joint.sum((1, 2))
    return (d[a][:, b].contiguous(), truth[a][:, b].contiguous(),
            valid_range(x[:, a]), valid_range(y[:, b]), dict(
                p1=a, p2=b, discarded_mass=(1-retained).clamp_min(0), full_sizes=tuple(d.shape)))


class LearnedRectLeaf:
    """Chunked full-feature inference with fresh exact call baselines.

    Cached residuals are specific to each alternating half-step. No entire
    full-hand frontier feature array is materialized. Both heads are predicted
    by the frozen model; only the requested CF head is retained.
    """
    def __init__(self, net, last, actor, mapping, chunk=4096, cpu_cache=False, grouped=True):
        self.net, self.last, self.actor = net, last, actor
        self.ids = (mapping['p1'], mapping['p2'])
        self.chunk, self.cache = chunk, {}
        self.cpu_cache=cpu_cache
        self.grouped=grouped
        self.fresh, self.slot = True, 0
        self.call = (1-2*net.truth.permute(2, 0, 1))*net.deal[None] if hasattr(net, 'truth') else None

    def value(self, rx, ry, seat):
        if self.grouped:return self.grouped_value(rx,ry,seat)
        net = self.net; h = len(net.deal)
        if self.slot not in self.cache:
            self.cache[self.slot] = (torch.empty(len(rx),2*h,dtype=rx.dtype,device='cpu',pin_memory=rx.is_cuda)
                                     if self.cpu_cache else rx.new_empty(len(rx),2*h))
        out = rx.new_empty(len(rx), len(self.ids[seat]))
        for begin in range(0, len(rx), self.chunk):
            sl = slice(begin, begin+self.chunk); n = len(rx[sl])
            raw_x, raw_y = rx.new_zeros(n, h), ry.new_zeros(n, h)
            raw_x[:, self.ids[0]] = rx[sl]; raw_y[:, self.ids[1]] = ry[sl]
            x, y = valid_range(raw_x), valid_range(raw_y)
            m0raw, m1raw = y @ net.deal.T, x @ net.deal
            from scripts.pbs18_core import normalize
            m0, m1 = normalize(x*m0raw), normalize(y*m1raw)
            c0, c1 = torch.empty_like(x), torch.empty_like(y)
            # Same per-claim arithmetic as PersistentLeaf, bounded by chunk.
            for claim, ids, payoff in self.groups_for(begin, n):
                sign = 1-2*self.actor
                c0[ids] = sign*(y[ids] @ payoff.T)/m0raw[ids].clamp_min(1e-30)
                c1[ids] = -sign*(x[ids] @ payoff)/m1raw[ids].clamp_min(1e-30)
            if self.fresh:
                f = net.feature_parts(self.last[sl], x, y, self.actor, m0, m1, c0, c1)
                residual=net.trunk(f)
                self.cache[self.slot][sl].copy_(residual,non_blocking=self.cpu_cache)
            else:
                residual=self.cache[self.slot][sl].to(rx.device,non_blocking=self.cpu_cache)
            if hasattr(net, 'compose'):
                values = net.compose(residual, c0, c1, m0, m1)
            else:
                values = net.project(residual+torch.cat((c0,c1),1), m0, m1)
            mass = raw_y @ net.deal.T if seat == 0 else raw_x @ net.deal
            out[sl] = (values[seat]*mass)[:, self.ids[seat]]
        return out

    def grouped_value(self,rx,ry,seat,*,boundary=None):
        """Sort once by claim, then gather only bounded per-claim chunks.

        Caches are stored in sorted order; the returned CF values retain the
        original frontier order. No giant per-row payoff tensor is allocated.
        """
        net=self.net;h=len(net.deal)
        # The engine may pass the full reach arrays. Gather *only this chunk*
        # instead of first copying the entire frontier for both players.
        # Flattened row order is still [batch, boundary, hand].
        nrows=len(rx) if boundary is None else len(rx)*len(boundary)
        def gather(value,rows):
            if boundary is None:return value[rows]
            return value[rows//len(boundary),boundary[rows%len(boundary)]]
        if self.slot not in self.cache:
            self.cache[self.slot]=(torch.empty(nrows,2*h,dtype=rx.dtype,device='cpu',pin_memory=rx.is_cuda)
                                   if self.cpu_cache else rx.new_empty(nrows,2*h))
        out=rx.new_empty(nrows,len(self.ids[seat]));sign=1-2*self.actor
        from scripts.pbs18_core import normalize
        for sl,rows,payoff in self.sorted_groups:
            raw_x=rx.new_zeros(len(rows),h);raw_y=ry.new_zeros(len(rows),h)
            raw_x[:,self.ids[0]]=gather(rx,rows);raw_y[:,self.ids[1]]=gather(ry,rows)
            x,y=valid_range(raw_x),valid_range(raw_y)
            m0raw,m1raw=y@net.deal.T,x@net.deal
            m0,m1=normalize(x*m0raw),normalize(y*m1raw)
            c0=sign*(y@payoff.T)/m0raw.clamp_min(1e-30)
            c1=-sign*(x@payoff)/m1raw.clamp_min(1e-30)
            if self.fresh:
                residual=net.trunk(net.feature_parts(self.last[rows],x,y,self.actor,m0,m1,c0,c1))
                self.cache[self.slot][sl].copy_(residual,non_blocking=self.cpu_cache)
            else:residual=self.cache[self.slot][sl].to(rx.device,non_blocking=self.cpu_cache)
            values=net.compose(residual,c0,c1,m0,m1) if hasattr(net,'compose') else net.project(residual+torch.cat((c0,c1),1),m0,m1)
            mass=raw_y@net.deal.T if seat==0 else raw_x@net.deal
            out[rows]=(values[seat]*mass)[:,self.ids[seat]]
        return out

    def setup_groups(self, truth):
        # Feature model classes differ in the name used for stored truth.
        self.payoffs = (1-2*truth.permute(2,0,1))*self.net.deal[None]
        self.sorted_groups=[];offset=0
        for claim in self.last.unique().cpu().tolist():
            indices=torch.where(self.last==claim)[0]
            for begin in range(0,len(indices),self.chunk):
                rows=indices[begin:begin+self.chunk]
                self.sorted_groups.append((slice(offset,offset+len(rows)),rows,self.payoffs[int(claim)]));offset+=len(rows)
        self.groups = {}
        for begin in range(0,len(self.last),self.chunk):
            at=self.last[begin:begin+self.chunk]
            self.groups[begin] = [(int(c), torch.where(at==c)[0], self.payoffs[int(c)])
                                  for c in at.unique().cpu().tolist()]

    def groups_for(self, begin, n):
        return self.groups[begin]


class RepairEngine(GSGEngine):
    def __init__(self, tree, d, truth, batch=1, *, net=None, mapping=None,
                 full_truth=None, average_leaves=False, refresh=4, graph=True, leaf_chunk=4096,cpu_cache=False,
                 backup_chunk_rows=8192):
        super().__init__(tree,d,truth,batch,graph=graph,leaf_chunk=leaf_chunk)
        self.average_leaves, self.refresh = average_leaves, refresh
        self.phase, self.fresh, self.correcting = 0, True, True
        self.graphs = {}
        if net is not None and len(tree.boundary):
            self.leaf = LearnedRectLeaf(net,tree.lasts[tree.boundary].expand(batch,-1).reshape(-1),
                                       tree.actor,mapping,leaf_chunk,cpu_cache=cpu_cache)
            self.leaf.setup_groups(full_truth)
        if cpu_cache and graph:raise ValueError('Host residual caching is for eager shared openings only')
        self.learned = net is not None
        if average_leaves:
            self.phase1_sums = [torch.zeros_like(p) for p in self.p]
            self.previous = [d.new_zeros(batch,len(tree.boundary),h) for h in self.hands]
        # Backup products are bounded by whole parent groups. Cutting through
        # one parent's actions would change the floating-point reduction; each
        # parent's complete action list remains in exactly the original order.
        from bisect import bisect_left
        self.backup_chunks=[]
        for level in tree.levels:
            edges=level['edges']
            if not len(edges):self.backup_chunks.append([]);continue
            first=int(edges[0]);end=int(edges[-1])+1
            starts=tree.offsets[level['active_nodes']].cpu().tolist()+[end]
            parts=[];begin=first
            while begin<end:
                stop=starts[bisect_left(starts,min(begin+backup_chunk_rows,end))]
                parts.append(slice(begin-first,stop-first));begin=stop
            self.backup_chunks.append(parts)

    def reaches(self,p,x,y):
        """Independent raise-edge products in bounded groups; no reductions."""
        tr=self.tree
        result=[x.new_zeros(len(x),tr.n,x.shape[-1]),y.new_zeros(len(y),tr.n,y.shape[-1])]
        result[0][:,0]=x;result[1][:,0]=y
        for level in tr.levels:
            rr=level['raises'];actor=level['actor']
            for seat in (0,1):
                for begin in range(0,len(rr),8192):
                    part=rr[begin:begin+8192]
                    value=result[seat][:,tr.parent[part]]
                    if seat==actor:value=value*p[seat][:,level['raise_local'][begin:begin+8192]]
                    result[seat][:,tr.child[part]]=value
                    del value
        return result

    def normalize(self,z,seat):
        # Keep the original full parent reduction. Only the independent
        # gather/divide/fallback portion is chunked, so parent sums do not
        # acquire new rounding from partial accumulation.
        tr=self.tree;parents=tr.decision_parent[seat]
        mass=z.new_zeros(len(z),len(tr.decision_nodes[seat]),z.shape[-1])
        mass.index_add_(1,parents,z)
        out=torch.empty_like(z)
        for begin in range(0,len(parents),8192):
            sl=slice(begin,begin+8192);total=mass[:,parents[sl]]
            out[:,sl]=torch.where(total>0,z[:,sl]/total.clamp_min(torch.finfo(z.dtype).tiny),
                (1/tr.degrees[tr.parents[seat][sl]].to(z.dtype))[None,:,None])
        return out

    def average(self):return tuple(self.normalize(z,s) for s,z in enumerate(self.sums))

    def close(self):
        # Graphs own private allocation pools. Finish outstanding work before
        # destroying their executables and releasing engine tensor storage.
        # In particular, observer copies must finish before their source graph
        # pools can be returned to the allocator.
        if self.d.is_cuda:
            torch.cuda.synchronize(self.d.device)
        graphs = list(self.graphs.values())
        if self.graph is not None:
            graphs.append(self.graph)
        for graph in {id(g): g for g in graphs}.values():
            graph.reset()
        self.graphs.clear()
        self.graph = None

    def reset(self,x,y):
        # All regrets are zero here: regret matching is exactly uniform over
        # each parent's legal actions. Avoid building several edge-by-hand
        # normalization tensors just to obtain that known initial policy.
        self.x.copy_(x);self.y.copy_(y);self.counter.zero_()
        for s in (0,1):
            self.reg[s].zero_();self.sums[s].zero_()
            uniform=1/self.tree.degrees[self.tree.parents[s]].to(self.p[s].dtype)
            self.p[s].copy_(uniform[None,:,None])
        if self.average_leaves:
            for z in self.phase1_sums+self.previous:z.zero_()

    def leaves(self, reaches, seat):
        if self.learned:
            self.leaf.slot=seat;self.leaf.fresh=self.fresh
        if self.learned and self.leaf.grouped:
            value=self.leaf.grouped_value(*reaches,seat,boundary=self.tree.boundary).reshape(
                self.batch,len(self.tree.boundary),self.hands[seat])
        else:value=super().leaves(reaches,seat)
        if self.average_leaves and self.correcting:
            # The formula is pointwise. Bounded chunks avoid several full-size
            # frontier temporaries (multiple GiB at the opening), while keeping
            # precisely the same operations and floating-point precision.
            flat=value.reshape(-1,value.shape[-1]);prior=self.previous[seat].reshape_as(flat)
            for begin in range(0,len(flat),8192):
                sl=slice(begin,begin+8192)
                result=linear_cfr_avg_difference(flat[sl],prior[sl],self.counter,roundoff_zero=True)
                prior[sl].copy_(flat[sl]);flat[sl].copy_(result)
            return value
        return value

    def step(self,observer=None):
        if not self.average_leaves:
            return super().step(observer)
        tr=self.tree;t=self.counter+1
        for seat in (0,1):
            reach=self.reaches(self.p,*self.ones)
            sums=self.sums if seat==0 else self.phase1_sums
            for s in (0,1):
                for begin in range(0,len(tr.parents[s]),8192):
                    sl=slice(begin,begin+8192)
                    sums[s][:,sl].add_(t*reach[s][:,tr.parents[s][sl]]*self.p[s][:,sl])
            # Current reaches are needed for accumulation and later backup,
            # never during averaged-leaf inference or an attacker callback.
            # Recompute them afterwards using the identical operation order.
            # This removes two full node-by-hand arrays from that peak.
            del reach
            if seat==0 and observer is not None:
                belief=tuple(sums) if getattr(self,'raw_beliefs',False) else tuple(self.normalize(z,s) for s,z in enumerate(sums))
                observer(self.p,belief)
                del belief
            if len(tr.boundary):
                average=tuple(self.normalize(z,s) for s,z in enumerate(sums))
                avg_reach=self.reaches(average,self.x,self.y)
                # The complete averaged edge policy is no longer needed once
                # its realization reaches are built. Release it before leaf
                # inference; at the opening it occupies almost two GiB.
                del average
                leaves=self.leaves(avg_reach,seat);del avg_reach
            else:leaves=None
            # Install the frontier in the value array *before* allocating
            # current reaches. The copied leaf vector is then dead; keeping
            # it in the caller throughout backup wastes another full frontier.
            initial_values=self.d.new_zeros(self.batch,tr.n,self.hands[seat])
            if leaves is not None:initial_values[:,tr.boundary]=leaves
            del leaves
            reach=self.reaches(self.p,*self.ones)
            reach[0].mul_(self.x[:,None]);reach[1].mul_(self.y[:,None])
            values,q=self.backup(self.p,reach,seat,None,initial_values=initial_values)
            del values,initial_values,reach
            parents=tr.decision_parent[seat];groups=len(tr.decision_nodes[seat])
            delta=q-q[:,tr.anchor[seat]]
            mass=q.new_zeros(self.batch,groups,self.hands[seat]);weighted=torch.zeros_like(mass)
            mass.index_add_(1,parents,self.p[seat]);weighted.index_add_(1,parents,delta*self.p[seat])
            advantage=delta-(weighted/mass.clamp_min(torch.finfo(q.dtype).tiny))[:,parents]
            del delta,weighted
            scale=torch.zeros_like(mass);del mass
            scale.scatter_reduce_(1,parents[None,:,None].expand_as(q),q.abs(),reduce='amax',include_self=True)
            epsilon=8*torch.finfo(q.dtype).eps;del q
            advantage=torch.where(advantage.abs()>epsilon*scale[:,parents],advantage,0.)
            del scale
            self.reg[seat].add_(advantage).clamp_min_(0)
            del advantage
            self.p[seat].copy_(self.normalize(self.reg[seat],seat))
        self.counter.add_(1)

    def backup(self,p,reaches,seat,leaves,best_response=False,*,initial_values=None):
        """Same public backup, without full-level gather/product temporaries."""
        tr=self.tree;h=self.hands[seat]
        v=self.d.new_zeros(self.batch,tr.n,h) if initial_values is None else initial_values
        own_q=torch.zeros_like(p[seat])
        if len(tr.boundary) and leaves is not None:v[:,tr.boundary]=leaves
        for level,parts in reversed(list(zip(tr.levels,self.backup_chunks))):
            actor,edges,rr=level['actor'],level['edges'],level['raises']
            if not len(edges):continue
            q=self.d.new_zeros(self.batch,len(edges),h);start=edges[0]
            # Preserve the original grouped matrix multiplications exactly.
            for claim,ids in level['calls']:
                factor=reaches[1-seat][:,tr.parent[ids]]
                if actor!=seat:factor=factor*p[actor][:,tr.local[ids]]
                payoff=self.u[claim]*(1 if actor==1 else -1)
                q[:,ids-start]=factor@payoff.T if seat==0 else -(factor@payoff)
            for begin in range(0,len(rr),8192):
                part=rr[begin:begin+8192]
                q[:,part-start]=v[:,tr.child[part]]
            if actor==seat:
                own_q[:,level['local']]=q
                if best_response:
                    # Only expanded parents are reduced. Frontier values at
                    # this depth must survive, as in the original implementation.
                    v[:,level['active_nodes']]=-torch.inf
                    v.scatter_reduce_(1,tr.parent[edges][None,:,None].expand_as(q),q,
                                      reduce='amax',include_self=True)
                else:
                    for part in parts:
                        v.index_add_(1,tr.parent[edges[part]],q[:,part]*p[actor][:,level['local'][part]])
            else:v.index_add_(1,tr.parent[edges],q)
            # Loop locals otherwise retain the previous level's q while the
            # next level is allocated.
            del q
        return v,own_q

    def prepare_graph(self,x,y):
        if self.graphs or not self.graph_requested or not self.d.is_cuda:return
        # Cache allocation and kernels are warmed outside capture. Phase caches
        # have persistent addresses. Share the graph memory pool sequentially.
        start=time.perf_counter();self.reset(x,y)
        stream=_warmup_stream(self.d.device);stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.fresh=True;self.step();self.fresh=False;self.step()
        torch.cuda.current_stream().wait_stream(stream)
        for fresh in (True,False) if self.learned else (True,):
            self.reset(x,y);self.fresh=fresh
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,pool=next(iter(self.graphs.values())).pool() if self.graphs else None):self.step()
            self.graphs[fresh]=g
        self.reset(x,y);self.graph_seconds=time.perf_counter()-start

    @torch.no_grad()
    def stream(self,x,y,updates,requests,consume,log=None,raw_beliefs=False,resume=None,checkpoint=None,checkpoint_every=512):
        self.prepare_graph(x,y);self.reset(x,y);self.raw_beliefs=raw_beliefs
        assert all(1<=k<=updates for k in requests)
        start_update=0
        if resume is not None:
            for name in ('p','reg','sums','phase1_sums','previous'):
                if name in resume:
                    for target,source in zip(getattr(self,name),resume[name]):target.copy_(source.to(target.device))
            self.counter.copy_(resume['counter'].to(self.counter.device));start_update=int(self.counter)
            if 'p' not in resume:
                for seat in (0,1):self.p[seat].copy_(self.normalize(self.reg[seat],seat))
            assert not requests or min(requests)>start_update,'A pending draw predates the checkpoint'
            assert start_update%self.refresh==0 or not self.learned,'Resume must precede a fresh leaf update'
        start=time.perf_counter()
        for it in range(start_update+1,updates+1):
            self.fresh=(it-1)%self.refresh==0 if self.learned else True
            if it in requests:
                # The final observation uses eager kernels. Its graph will
                # never be replayed again in this stream, so release that
                # separate workspace *before* reaches and export copies.
                if it==updates:self.close()
                self.step(lambda p,b:consume(it,requests[it],p,b))
            elif self.graphs:self.graphs[self.fresh].replay()
            else:self.step()
            if log and (it==1 or it%64==0 or it==updates):
                synchronize(x.device)
                maxima=[float(z.max()) for z in self.reg]
                if not all(math.isfinite(v) for v in maxima):raise FloatingPointError('Nonfinite regret in repaired search')
                memory={} if not x.is_cuda else dict(
                    allocated_gib=torch.cuda.memory_allocated(x.device)/2**30,
                    peak_allocated_gib=torch.cuda.max_memory_allocated(x.device)/2**30,
                    reserved_gib=torch.cuda.memory_reserved(x.device)/2**30,
                    free_gib=torch.cuda.mem_get_info(x.device)[0]/2**30)
                log(kind='repair_solve',update=it,updates=updates,seconds=time.perf_counter()-start,max_regret=maxima,**memory)
            if checkpoint is not None and (it%checkpoint_every==0 or it==updates):checkpoint(self.checkpoint_state())

    def checkpoint_state(self):
        result={'counter':self.counter.detach().to('cpu',copy=True)}
        # p is exactly regret matching of reg at an iteration boundary. Also,
        # P2's own realization strategy is unchanged between the half-steps,
        # so its two average arrays are identical; share their stored payload.
        for name in ('reg','sums','previous'):
            if hasattr(self,name):result[name]=[z.detach().to('cpu',copy=True) for z in getattr(self,name)]
        if hasattr(self,'phase1_sums'):
            other=self.phase1_sums[1]
            result['phase1_sums']=[self.phase1_sums[0].detach().to('cpu',copy=True),
                result['sums'][1] if torch.equal(other,self.sums[1]) else other.detach().to('cpu',copy=True)]
        return result

    def frontier_scores(self,deviation=False):
        previous=self.correcting;self.correcting=False;self.fresh=True
        offloaded={}
        try:
            # Branch ranking is an eager pass. Keeping the finished solver's
            # CUDA graph pools here needlessly overlaps two independent peak
            # workspaces (almost 9 GiB of graph storage in the failed game).
            # No policy/regret arithmetic changes. Subsequent stream() calls
            # prepare their own graphs; no captured pointers survive this pass.
            self.close()
            # Selection never uses second-phase averages or previous neural
            # values. Preserve them on host at *all* roots, not just opening.
            if self.average_leaves and self.d.is_cuda:
                for name in ('phase1_sums','previous'):
                    offloaded[name]=[z.to('cpu',copy=True) for z in getattr(self,name)]
                    setattr(self,name,offloaded[name])
                torch.cuda.empty_cache()
            return self._frontier_scores_bounded(deviation)
        finally:
            for name,arrays in offloaded.items():setattr(self,name,[z.to(self.d.device) for z in arrays])
            self.correcting=previous

    def _frontier_scores_bounded(self,deviation):
        tr=self.tree;p=self.average();reach=self.reaches(p,self.x,self.y)
        ii=tr.boundary;root=(self.x*(self.y@self.d.T)).sum(1,keepdim=True)
        def mass(r):return ((r[0][:,ii]@self.d)*r[1][:,ii]).sum(-1)/root.clamp_min(1e-30)
        score=mass(reach);dev=torch.zeros_like(score)
        if deviation:
            for seat in (0,1):
                leaves=self.leaves(reach,seat)
                values,q=self.backup(p,reach,seat,leaves,best_response=True)
                del values,leaves
                maxima=q.new_full((self.batch,tr.n,self.hands[seat]),-torch.inf)
                maxima.scatter_reduce_(1,tr.parents[seat][None,:,None].expand_as(q),q,reduce='amax',include_self=True)
                greedy=self.normalize((q==maxima[:,tr.parents[seat]]).to(q.dtype),seat)
                # Release backup temporaries before deviation-reach arrays.
                del q,maxima
                profile=list(p);profile[seat]=greedy
                deviating_reach=self.reaches(profile,self.x,self.y)
                del profile,greedy
                candidate=mass(deviating_reach);del deviating_reach
                dev=torch.maximum(dev,candidate);del candidate
        return score,dev

    def values(self,policy=None,br=False):
        previous=self.correcting;self.correcting=False;self.fresh=True
        try:return super().values(policy,br)
        finally:self.correcting=previous


class RepairSearch(GSGSearch):
    def __init__(self,d,truth,*,net=None,average_leaves=False,support='original',
                 defender=0,updates=2048,opening_updates=None,refresh=4,late_updates=None,**kw):
        super().__init__(d,truth,**kw)
        self.net,self.average_leaves,self.support=net,average_leaves,support
        self.defender,self.updates,self.opening_updates=defender,updates,opening_updates or updates
        self.refresh=refresh
        self.late_updates=late_updates

    def budget(self,last,unused):
        return self.opening_updates if last<0 else (self.late_updates if self.late_updates is not None and last>=48 else self.updates)

    def _engine(self,tree,cd,ct,cx,mapping):
        graph=self.graph and tree.last>=0
        if graph and cd.is_cuda:
            # Empirical conservative envelope: policy/regret/average arrays,
            # leaf caches and both captured half-step workspaces. Count cached
            # allocator blocks as available, but reserve 30% headroom for the
            # campaign's retained opponent data and eager observation phases.
            payload=sum(len(tree.seat_edges[s])*cd.shape[s] for s in (0,1))*len(cx)*cd.element_size()
            available=torch.cuda.mem_get_info(cd.device)[0]+torch.cuda.memory_reserved(cd.device)-torch.cuda.memory_allocated(cd.device)
            if 24*payload>.70*available:
                graph=False
                self.log(kind='search_memory_plan',last=tree.last,edges=tree.e,
                         mode='eager_gpu_with_host_leaf_cache',
                         estimated_graph_gib=24*payload/2**30,available_gib=available/2**30)
        return RepairEngine(tree,cd,ct,len(cx),net=self.net,mapping=mapping,full_truth=self.t,
                            average_leaves=self.average_leaves,refresh=self.refresh,
                            graph=graph,leaf_chunk=self.leaf_chunk,
                            cpu_cache=not graph and self.net is not None)

    @torch.no_grad()
    def prepare(self,last,actor,x,y,*,extensions=None):
        if getattr(self,'before_prepare',None) is not None:
            self.before_prepare()
        start=time.perf_counter();remaining=self.t.shape[-1]-last-1
        cd,ct,cx,cy,mapping=restrict_root(self.d,self.t,x,y,0 if last<0 else self.mass_budget,
                                       'full' if last<0 else self.support,self.defender)
        terminal=remaining<=self.terminal_cutoff
        depth=max(2,2*((remaining+1)//2)) if terminal else 4
        base=edge_count(remaining,depth,last<0);extra=int(base*self.growth_ratio)
        frozen=extensions is not None;extensions=list(extensions or []);stages=[];used=0
        for stage in range(0 if terminal or frozen else self.passes):
            tree=GSGTree(self.t.shape[-1],last,actor,self.d.device,depth,extensions)
            engine=self._engine(tree,cd,ct,cx,mapping)
            engine.stream(cx,cy,self.selection_updates,{},lambda *args:None,
                          log=lambda **v:self.log(**dict(v,solve_phase='branch_selection',
                                                        growth_stage=stage+1,growth_stages=self.passes)))
            reach,dev=engine.frontier_scores(self.deviation_share>0)
            new,cost,coverage=select_growth(tree,reach,dev,extra*(stage+1)//self.passes-used,
                                            self.max_depth,self.deviation_share)
            extensions.extend(new);used+=cost;stages.append(dict(stage=stage,edges=tree.e,**coverage))
            engine.close()
            del engine,tree,reach,dev;gc.collect()
            if self.d.is_cuda:torch.cuda.empty_cache()
        tree=GSGTree(self.t.shape[-1],last,actor,self.d.device,depth,extensions)
        engine=self._engine(tree,cd,ct,cx,mapping)
        metrics=dict(last=last,actor=actor,base_edges=base,edges=tree.e,nodes=tree.n,
                     extensions=extensions,depth=tree.depth,hands=list(cd.shape),support=self.support,
                     learned=self.net is not None,average_leaves=self.average_leaves,
                     discarded_mass=mapping['discarded_mass'].cpu().tolist(),stages=stages,
                     setup_growth_seconds=time.perf_counter()-start)
        self.last_metrics=metrics
        return engine,cx,cy,mapping,metrics

    @torch.no_grad()
    def sampled_block(self,last,actor,x,y,updates,draw):
        """Export the selected pre-update block without an unused CFR update.

        The played policy and its belief policy already exist at the observer
        boundary. Completing that last update cannot affect either export, but
        overlaps their copies with the largest leaf/backup allocations. The
        complete opening/moment streams keep their original update semantics.
        """
        if not 1 <= int(draw) <= int(updates):
            raise ValueError('Draw outside update range')
        engine,cx,cy,mapping,metrics=self.prepare(last,actor,x,y)
        result={}
        def consume(it,unused,p,b):
            result.update(policy=tuple(z.clone() for z in p),
                          belief=tuple(z.clone() for z in b))
            raise _SampledBlockReady
        try:
            try:
                engine.stream(cx,cy,int(draw),{int(draw):None},consume,
                              log=lambda **v:self.log(**dict(v,solve_phase='sampled_policy',
                                                           policy_budget=int(updates),sampled_draw=int(draw))))
            except _SampledBlockReady:
                pass
            else:
                raise RuntimeError('Selected block was not observed')
            result.update(tree=engine.tree,mapping=mapping,metrics=metrics)
        finally:
            engine.close()
        from scripts.pbs_recursive_growth import FullHandRows
        result['rows']=FullHandRows(result['tree'],result['policy'],mapping,self.d,self.t,x,y)
        result['belief_rows']=FullHandRows(result['tree'],result['belief'],mapping,self.d,self.t,x,y)
        del engine;gc.collect()
        return result
