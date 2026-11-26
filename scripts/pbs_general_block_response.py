"""Own-D1 queries for fixed, odd-depth and belief-dependent search blocks.

Only public histories enter queries. Every current-block iterate is integrated;
sampled past iterates are propagated with their matching belief policies.
"""
from collections import defaultdict
from dataclasses import dataclass
import contextlib
import gc
import hashlib
import time
import numpy as np
import torch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs_block_response_service import claims, BlockD1
from scripts.pbs_recursive_growth import FullHandRows


class Topology:
    """Small CPU index, independent of GPU engines and regret buffers."""
    def __init__(self, tree):
        self.last, self.actor, self.k = tree.last, tree.actor, tree.k
        self.masks = tuple(map(int, tree.masks)); self.index = dict(zip(self.masks, range(len(self.masks))))
        self.offset = tree.offsets.cpu().numpy().astype(np.int64)
        self.degree = tree.degrees.cpu().numpy().astype(np.int64)
        self.column = tree.column.cpu().numpy().astype(np.int64)
        self.parent = tree.parent.cpu().numpy().astype(np.int64)
        self.actors = tree.actors.cpu().numpy().astype(np.int64)
        self.e = tree.e

    def route(self, root, history):
        """Return reached node, within-block path and actual next block root."""
        current, node, path = root, 0, []
        for claim in claims(history ^ root):
            if self.degree[node] == 0: return node, path, current
            start, degree = self.offset[node], self.degree[node]
            col = self.column[start:start+degree]
            at = np.flatnonzero(col == claim+1)
            if len(at) != 1: raise ValueError('History is not a legal continuation')
            edge = int(start+at[0]); path.append((current.bit_count()%2, edge))
            current |= 1 << claim
            node = self.index[(current ^ root) >> (self.last+1)]
        return node, path, current if self.degree[node] == 0 else None

    def outgoing(self, node):
        return list(range(int(self.offset[node]), int(self.offset[node]+self.degree[node])))


@dataclass
class Packet:
    topology: Topology
    mean: torch.Tensor
    sampled: torch.Tensor
    belief: torch.Tensor
    edges: tuple
    seconds: float
    raw_beliefs: bool = False


def mode(agent):
    return agent.mode() if hasattr(agent, 'mode') else contextlib.nullcontext()


def budget(agent, last):
    return agent.budget(last, getattr(agent, 'updates', 512)) if hasattr(agent, 'budget') else getattr(agent,'updates',512)


def clear(agent):
    if hasattr(agent, 'clear'): agent.clear()


@torch.no_grad()
def observe_uniform(agent, last, actor, x, y, draws, edges=None, *, moments=True, log=None, callback=None, inverse=None):
    """Run the archived/deployed engine, including its precision and refresh."""
    started = time.perf_counter(); s = getattr(agent, 'search', agent); device = s.d.device
    T = budget(agent, last); x, y = x.to(device), y.to(device)
    draws = torch.as_tensor(draws, dtype=torch.long).cpu()
    assert len(x) == len(y) and (draws >= 1).all() and (draws <= T).all()
    # The shared opening has one PBS and several independently requested draws.
    shared = len(x) == 1
    assert inverse is not None or shared or len(draws) == len(x)
    tr = s.tree(last, actor); topo = Topology(tr)
    ee = torch.arange(tr.e, device=device) if edges is None else torch.tensor(edges, device=device, dtype=torch.long)
    sampled = torch.empty(len(draws), len(ee), len(s.d)); belief = torch.empty_like(sampled)
    wanted = set(draws.tolist()) | (set(callback.iterations) if callback is not None else set())
    limit = T if moments else max(wanted)

    def save(it, p, b):
        ids = torch.where(draws == it)[0]
        if len(ids):
            src = inverse[ids] if inverse is not None else torch.zeros_like(ids) if shared else ids
            sampled[ids] = p[src.to(device)[:, None], ee[None]].cpu()
            belief[ids] = b[src.to(device)[:, None], ee[None]].cpu()
        if callback is not None: callback(it, tr, p, b)

    terminal = hasattr(s, 'terminal') and s.terminal(last)
    with mode(agent):
        if terminal:
            engine = s._engine(last, actor, len(x))
            times = torch.tensor(sorted(wanted | {limit}), device=device)
            engine.run(x, y, limit, draws=times, observer=save, values=False, log=log)
            mean = engine.sums[:, ee] / (T*(T+1)/2) if moments else x.new_empty(len(x), 0, len(s.d))
        elif s.depth(last) > 2:
            engine = s._engine(last, actor, len(x)); engine.prepare_graphs(x, y); engine.reset(x, y)
            for it in range(1, limit+1):
                engine.fresh = (it-1) % engine.refresh == 0
                observe_now = it in wanted
                if engine.graphs and not observe_now: engine.graphs[engine.fresh].replay()
                else: engine.step((lambda p,b: save(it,p,b)) if observe_now else None)
                if log and (it == 1 or it % 128 == 0 or it == limit):
                    log(kind='integrating', last=last, actor=actor, update=it, updates=limit, batch=len(x))
            mean = engine.sums[0][:, ee] / (T*(T+1)/2) if moments else x.new_empty(len(x), 0, len(s.d))
        else:
            clear(agent)
            engine = s.engine_type(tr, s.net, len(x), False, graph=device.type == 'cuda')
            engine.x.copy_(x); engine.y.copy_(y); engine.draws.fill_(T); engine.reset(); engine.real_rows=len(x)
            for it in range(1, limit+1):
                engine.advance(it)
                if it in wanted:
                    save(it, engine.pack(*engine.iterate), engine.pack(*engine.averages[0]))
                if log and (it == 1 or it % 256 == 0 or it == limit):
                    log(kind='integrating', last=last, actor=actor, update=it, updates=limit, batch=len(x))
            if moments:
                average = engine.pack(*engine.averages[0]); ones = torch.ones_like(x)
                reach = tr.reaches(average, ones, ones)
                own = torch.where((tr.actors[tr.parent[ee]] == 0)[None,:,None],
                    reach[0][:,tr.parent[ee]], reach[1][:,tr.parent[ee]])
                mean = average[:,ee]*own
            else: mean = x.new_empty(len(x),0,len(s.d))
        mm=mean.cpu()
        if inverse is not None:mm=mm[inverse]
        result = Packet(topo, mm, sampled, belief, tuple(ee.cpu().tolist()), time.perf_counter()-started)
        del mean, engine; clear(agent)
    return result


@torch.no_grad()
def gsg_mean_rows(engine, mapping, d, t, x, y, edges, T, *, topology=None, fallback=None):
    """Lift exact compressed moments, including own reach of fallback hands."""
    tr = engine.tree; ee = torch.as_tensor(edges, device=d.device, dtype=torch.long)
    topo = topology or Topology(tr)
    fallback = fallback or FullHandRows(tr,engine.p,mapping,d,t,x,y)
    if len(ee)>8192:
        # Index broadcasting across millions of edges and all private hands
        # otherwise creates multi-GiB int64 temporaries. Spill only bounded
        # chunks; arithmetic and float32 storage remain unchanged.
        out=torch.empty(len(x),len(ee),len(d),dtype=x.dtype,device='cpu')
        for start in range(0,len(ee),8192):
            part=gsg_mean_rows(engine,mapping,d,t,x,y,ee[start:start+8192],T,topology=topo,fallback=fallback)
            out[:,start:start+len(part[0])]=part.cpu()
        return out
    out = x.new_zeros(len(x),len(ee),len(d))
    # Fallback actions are constant across iterates. Compute their path product
    # only for requested rows; do not multiply active-hand sums by reach twice.
    for seat,key in ((0,'p1'),(1,'p2')):
        ids = torch.where(tr.actors[tr.parent[ee]] == seat)[0]; es=ee[ids]
        if not len(es): continue
        active = mapping[key]
        out[:,ids[:,None],active[None]] = engine.sums[seat][:,tr.local[es]]/(T*(T+1)/2)
        missing = torch.ones(len(d),dtype=torch.bool,device=d.device);missing[active]=False
        if not bool(missing.any()): continue
        # FullHandRows fallback is indexed by the parent's latest claim.
        for start in range(0,len(es),4096):
            sub=es[start:start+4096]; ii=ids[start:start+4096]
            value=x.new_ones(len(x),len(sub),int(missing.sum()))
            paths=[]
            for e in sub.cpu().tolist():
                seq=claims(topo.masks[topo.parent[e]] << (tr.last+1));previous=tr.last;path=[]
                for j,claim in enumerate(seq):
                    if (tr.actor+j)%2==seat:path.append((previous+1,claim+1))
                    previous=claim
                path.append((previous+1,int(topo.column[e])));paths.append(path)
            rule=fallback.fallback[seat][...,missing]
            for j in range(max(map(len,paths),default=0)):
                active=[i for i,p in enumerate(paths) if j<len(p)]
                rr=torch.tensor(active,device=d.device)
                ll=torch.tensor([paths[i][j][0] for i in active],device=d.device)
                cc=torch.tensor([paths[i][j][1] for i in active],device=d.device)
                value[:,rr]*=rule[:,ll,cc]
            out[:,ii[:,None],torch.where(missing)[0][None]]=value
    return out


@torch.no_grad()
def observe_gsg(search, root, x, y, draws, edges=None, *, moments=True, log=None, extensions=None, callback=None, prepared=None):
    started=time.perf_counter();last=root.bit_length()-1;actor=root.bit_count()%2;T=budget(search,last)
    x,y=x.to(search.d.device),y.to(search.d.device);draws=torch.as_tensor(draws).cpu()
    engine,cx,cy,mapping,metrics=(prepared if prepared is not None else search.prepare(last,actor,x,y,extensions=extensions))
    tr=engine.tree;topo=Topology(tr);ee=list(range(tr.e)) if edges is None else list(edges)
    sampled=torch.empty(len(draws),len(ee),len(search.d));belief=torch.empty_like(sampled)
    def consume(it,unused,p,b):
        ids=torch.where(draws==it)[0]
        if len(ids):
            src=torch.zeros_like(ids) if len(x)==1 else ids
            pp=FullHandRows(tr,p,mapping,search.d,search.t,x,y)
            bb=FullHandRows(tr,b,mapping,search.d,search.t,x,y)
            for start in range(0,len(ee),8192):
                part=ee[start:start+8192];end=start+len(part)
                vp=pp.rows(part).cpu();vb=bb.rows(part).cpu()
                for dst,source in zip(ids.tolist(),src.tolist()):
                    sampled[dst,start:end].copy_(vp[source]);belief[dst,start:end].copy_(vb[source])
        if callback is not None:callback(it,tr,p,b,mapping)
    requests={int(i):None for i in draws.tolist()}
    if callback is not None:requests.update({i:None for i in callback.iterations})
    limit=T if moments else max(requests)
    engine.stream(cx,cy,limit,requests,consume,log=log,raw_beliefs=root==0)
    mean=gsg_mean_rows(engine,mapping,search.d,search.t,x,y,ee,T).cpu() if moments else torch.empty(len(x),0,len(search.d))
    packet=Packet(topo,mean,sampled,belief,tuple(ee),time.perf_counter()-started,raw_beliefs=root==0)
    del engine;gc.collect()
    return packet,metrics


class GeneralPopulation:
    """Per-particle block boundaries, with exact local realization moments."""
    def __init__(self,agent,seat,opening,draws,*,particles=8,seed=191904,batch=8,store=None,log=None,gsg=False):
        self.search=agent;self.seat=seat;self.h=len(agent.d);self.k=agent.t.shape[-1]
        self.particles=particles;self.seed=seed;self.batch=batch;self.store=store;self.log=log or (lambda **kw:None)
        self.gsg=gsg;self.opening=opening;self.opening_draws=torch.as_tensor(draws)
        self.opening_belief_rows={}
        self.probs={};self.reaches={};self.ess={};self.states={};self.plans={};self.rowcache={}
        self.plan_inputs={}
        self.observations=0;self.seconds=0.;self.unique_rows=0
        x=torch.full((1,self.h),1/self.h)
        for p in range(particles):self.states[0,p]=(x.clone(),x.clone(),torch.ones(self.h,dtype=torch.float64))
        self.plans[0,None]=(opening.topology,None)

    def draw(self,root,p):
        if root==0:return int(self.opening_draws[p])
        T=budget(self.search,root.bit_length()-1)
        token=hashlib.sha256(f'{self.seed}:{root}'.encode()).digest()
        rng=np.random.default_rng(int.from_bytes(token[:8],'little'))
        u=(np.arange(self.particles)+rng.random(self.particles))/self.particles;rng.shuffle(u)
        # Invert triangular CDF exactly up to ordinary double rounding.
        return int(np.searchsorted(np.arange(1,T+1).cumsum()/(T*(T+1)/2),u[p])+1)

    def plan(self,root,p):
        key=(root,None if root==0 else p)
        if key in self.plans:return self.plans[key]
        x,y,_=self.states[root,p]
        if self.gsg:
            token=(root.bit_length(),root.bit_count()%2,hashlib.sha256(x.numpy().tobytes()+y.numpy().tobytes()).hexdigest())
            if token in self.plan_inputs:
                self.plans[key]=self.plan_inputs[token];return self.plans[key]
            prepared=self.search.prepare(root.bit_length()-1,root.bit_count()%2,x.to(self.search.d.device),y.to(self.search.d.device))
            engine,_,_,_,metrics=prepared;topo=Topology(engine.tree)
            self.plans[key]=(topo,metrics['extensions']);del prepared,engine;gc.collect()
            self.plan_inputs[token]=self.plans[key]
        else:self.plans[key]=(Topology(self.search.tree(root.bit_length()-1,root.bit_count()%2)),None)
        return self.plans[key]

    def rows(self,root,p,edges):
        if root==0:
            belief=self.opening.belief[p,edges]
            if self.opening.raw_beliefs:
                topo=self.opening.topology
                for i,e in enumerate(edges):
                    node=int(topo.parent[e]);key=p,node
                    if key not in self.opening_belief_rows:
                        ee=topo.outgoing(node)
                        raw=self.opening.belief[p:p+1,ee].to(self.search.d.device)
                        total=raw.sum(1,keepdim=True)
                        normalized=torch.where(total>0,raw/total.clamp_min(torch.finfo(raw.dtype).tiny),torch.full_like(raw,1/len(ee)))
                        self.opening_belief_rows[key]=normalized[0].cpu()
                    belief[i]=self.opening_belief_rows[key][e-int(topo.offset[node])]
            return self.opening.mean[0,edges],self.opening.sampled[p,edges],belief
        cache=self.rowcache[root,p]
        return tuple(torch.stack([cache[e][j] for e in edges]) for j in range(3))

    def moments(self,root,p,edges):
        if root==0:return self.opening.mean[0,edges]
        return torch.stack([self.rowcache[root,p][e][0] for e in edges])

    def fill(self,needs):
        """Union requested rows, then batch distinct uniform-tree PBS roots."""
        groups=defaultdict(list)
        for (root,p),edges in needs.items():
            if root==0:continue
            cache=self.rowcache.setdefault((root,p),{})
            fresh=sorted(set(edges)-cache.keys())
            if not fresh:continue
            group=(root.bit_length()-1,root.bit_count()%2)
            if self.gsg:
                x,y,_=self.states[root,p]
                # Identical public inputs share one solve, even when several
                # private construction draws must be retained from it.
                token=hashlib.sha256(x.numpy().tobytes()+y.numpy().tobytes()).hexdigest()
                group=group+(token,tuple(self.plan(root,p)[1]))
            groups[group].append((root,p,fresh))
        for key,items in groups.items():
            last,actor=key[:2]
            if self.gsg:cap=len(items)
            elif isinstance(self.batch,list):
                depth=self.search.depth(last)
                candidates=[r for r in self.batch if r['depth']==depth and r['actor']==actor]
                if not candidates:candidates=[r for r in self.batch if r['depth']==depth]
                cap=min(candidates,key=lambda r:abs(r['last']-last))['batch'] if candidates else 4
            else:cap=self.batch
            for begin in range(0,len(items),cap):
                part=items[begin:begin+cap];edges=sorted({e for _,_,ee in part for e in ee})
                x=torch.cat([self.states[r,p][0] for r,p,_ in part]);y=torch.cat([self.states[r,p][1] for r,p,_ in part])
                draws=torch.tensor([self.draw(r,p) for r,p,_ in part])
                if self.gsg:
                    r,p,_=part[0];packet,_=observe_gsg(self.search,r,x[:1],y[:1],draws,edges,log=self.log,extensions=self.plan(r,p)[1])
                else:
                    xy,inverse=torch.unique(torch.cat((x,y),1),dim=0,return_inverse=True)
                    first=torch.full((len(xy),),len(x),dtype=torch.long)
                    first.scatter_reduce_(0,inverse,torch.arange(len(x)),reduce='amin')
                    order=first.argsort();remap=torch.empty_like(order);remap[order]=torch.arange(len(order))
                    xy=xy[order];inverse=remap[inverse]
                    packet=observe_uniform(self.search,last,actor,xy[:,:self.h],xy[:,self.h:],draws,edges,log=self.log,inverse=inverse)
                self.observations+=1;self.unique_rows+=len(part);self.seconds+=packet.seconds
                lookup=dict(zip(edges,range(len(edges))))
                for i,(r,p,fresh) in enumerate(part):
                    cache=self.rowcache[r,p]
                    for e in fresh:
                        j=lookup[e];cache[e]=(packet.mean[0 if self.gsg else i,j].clone(),packet.sampled[i,j].clone(),packet.belief[i,j].clone())
                self.log(kind='block_query_done',last=last,actor=actor,batch=len(part),edges=len(edges),seconds=packet.seconds)

    def query(self,histories):
        missing=[]
        for hid in dict.fromkeys(map(int,histories)):
            if hid in self.reaches:continue
            saved=self.store.get('behavior',hid) if self.store else None
            if saved is not None:self.reaches[hid],self.probs[hid]=saved
            else:missing.append(hid)
        if not missing:return
        pending=[(hid,p,0) for hid in missing for p in range(self.particles)]
        sums={h:torch.zeros(self.h,self.k+1,dtype=torch.float64) for h in missing}
        reaches={h:torch.zeros(self.h,dtype=torch.float64) for h in missing}
        while pending:
            needs=defaultdict(set);routes=[]
            for hid,p,root in pending:
                x,y,own=self.states[root,p]
                if not bool(own.any()):continue
                topo,_=self.plan(root,p);node,path,boundary=topo.route(root,hid)
                if boundary is not None:
                    edges=[e for _,e in path]
                    if (boundary,p) not in self.states:needs[root,p].update(edges)
                    routes.append((hid,p,root,node,path,boundary,[]))
                else:
                    prior=[e for a,e in path if a==self.seat]
                    outgoing=topo.outgoing(node) if hid.bit_count()%2==self.seat else []
                    edges=outgoing+prior[-1:];needs[root,p].update(edges)
                    routes.append((hid,p,root,node,path,None,outgoing))
            self.fill(needs);pending=[]
            for hid,p,root,node,path,boundary,outgoing in routes:
                x,y,own=self.states[root,p];topo,_=self.plan(root,p)
                if boundary is not None:
                    assert boundary!=root,'Cannot enter a zero-depth block'
                    if (boundary,p) not in self.states:
                        xx,yy=x.to(self.search.d.device),y.to(self.search.d.device);ww=own.clone()
                        _,sample,belief=self.rows(root,p,[e for _,e in path])
                        for j,(actor,e) in enumerate(path):
                            b=belief[j:j+1].to(xx.device)
                            if actor==0:xx=valid_range(xx*b)
                            else:yy=valid_range(yy*b)
                            if actor==self.seat:ww*=sample[j].double()
                        self.states[boundary,p]=(xx.cpu(),yy.cpu(),ww)
                    pending.append((hid,p,boundary));continue
                prior=[e for a,e in path if a==self.seat]
                if outgoing:
                    m=self.moments(root,p,outgoing).double()*own[None]
                    sums[hid][:,topo.column[outgoing]]+=m.T
                    reaches[hid]+=m.sum(0)
                elif prior:reaches[hid]+=self.moments(root,p,prior[-1:])[0].double()*own
                else:reaches[hid]+=own
        for h in missing:
            r=reaches[h]/self.particles;mass=sums[h]
            den=mass.sum(1,keepdim=True);pi=mass/den.clamp_min(1e-300)
            pi[:,0]+=torch.where(den[:,0]>0,0.,1.)
            self.reaches[h]=r.numpy();self.probs[h]=pi.numpy()
            if self.store:self.store.put('behavior',h,self.reaches[h],self.probs[h])
        if self.store:self.store.commit()
