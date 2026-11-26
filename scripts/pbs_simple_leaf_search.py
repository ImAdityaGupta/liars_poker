"""Isolated finite screen: fresh deterministic leaves and optional correction.

`call` is a two-action restricted game ending in forced CALL. It uses ordinary
CFR+, since its leaf payoff is fixed. `half` and `learned` use modified CFR-AVG
with the same linearly sampled current-iterate / average-belief play contract.
"""
from functools import partial
import torch
from scripts.pbs_representation_runtime import RepresentationEngine, RepresentationSearch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs18_core import normalize


class HalfStencil:
    """No per-row [hand,hand] matrices and no CPU grouping inside a solve."""
    def __init__(self, d, call, last, actor, categories=None, canonical_call=False):
        self.actor = actor
        self.d = d if actor == 0 else d.T
        self.call = call if actor == 0 or canonical_call else call.transpose(1, 2)
        self.start = int(last.min())
        self.call = self.call[self.start:].contiguous()
        self.last = last-self.start
        self.claims = torch.arange(len(self.call), device=d.device)[None, :, None]
        self.legal = self.claims >= self.last[:, None, None]
        self.sign = torch.where(self.claims == self.last[:, None, None], 1., -1.)
        self.flat = self.call.flatten(0, 1)
        self.category_masks = None if categories is None else [
            ((categories[self.start:]==i)[None,:,None] & (self.claims>self.last[:,None,None])) for i in range(6)]

    def __call__(self, raw_x, raw_y):
        x, y = valid_range(raw_x), valid_range(raw_y)
        if self.actor: x, y = y, x
        m0, m1 = y@self.d.T, x@self.d
        q = (y[None]@self.call.transpose(1, 2)).transpose(0, 1)
        q = (q*self.sign)/m0[:, None].clamp_min(1e-30)
        q = q.masked_fill(~self.legal, -torch.inf)
        choice = q.argmax(1)
        best = q.gather(1, choice[:, None]).squeeze(1)
        weights = torch.zeros_like(q).scatter_(1, choice[:, None], x[:, None])*self.sign
        other = -(weights.flatten(1)@self.flat)/m1.clamp_min(1e-30)
        call0 = q.gather(1, self.last[:, None, None].expand(-1, 1, len(x[0]))).squeeze(1)
        wcall = torch.zeros_like(weights).scatter_(1, self.last[:, None, None].expand(-1, 1, len(x[0])), x[:, None])
        call1 = -(wcall.flatten(1)@self.flat)/m1.clamp_min(1e-30)
        a, b = .5*(call0+best), .5*(call1+other)
        values = (a, b) if self.actor == 0 else (b, a)
        if self.category_masks is None: return values
        runner=q.topk(min(2,q.shape[1]),dim=1).values[:,-1]
        runner=torch.where(torch.isfinite(runner),runner,best)
        parts=[best-runner,best-call0,((q>=best[:,None]-.1)&self.legal).sum(1)/self.legal.sum(1)]
        parts.extend(q.masked_fill(~mask,-torch.inf).max(1).values.clamp_min(-1) for mask in self.category_masks)
        return (*values,torch.stack(parts,1).flatten(1))


class SimpleLeafEngine(RepresentationEngine):
    def __init__(self, tree, net, batch, values=True, graph=True, refresh=4,
                 mode='half', stable_numerics=True, share_graph_pool=False, **kw):
        self.mode = mode
        super().__init__(tree, net, batch, values, graph=False, refresh=refresh,
                         stable_numerics=stable_numerics, **kw)
        self.feature_model=hasattr(net,'feature_arm')
        self.stencils = [(slice(i, i+256), HalfStencil(net.deal, net.call_payoff,
                            self.leaf_last[i:i+256], self.a,
                            net.categories[1:net.k+1].argmax(1) if self.feature_model else None))
                         for i in range(0, len(self.leaf_last), 256)] if mode not in ('call','fixed') else []
        if mode=='fixed' and len(self.leaf_last):
            self.fixed_matrices=net.frozen_payoff[self.a,tree.last+2:tree.k-1]
        self.refresh_graphs = {}
        if graph and tree.device.type == 'cuda':
            stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for flag in (True, False):
                    self.refresh_now = flag
                    for _ in range(2): self.step()
            torch.cuda.current_stream().wait_stream(stream)
            for flag in (True, False):
                self.reset(); self.refresh_now = flag; g = torch.cuda.CUDAGraph()
                pool=next(iter(self.refresh_graphs.values())).pool() if share_graph_pool and self.refresh_graphs else None
                with torch.cuda.graph(g,pool=pool): self.step()
                self.refresh_graphs[flag] = g
            self.reset()

    def direct_values(self, ranges, need):
        if self.mode in ('call','fixed'):
            # This fixed matrix payoff is independent of beliefs and learning.
            rx, ry = ranges
            px, py = rx.new_zeros(self.call_shape), ry.new_zeros(self.call_shape)
            px.reshape(-1, self.h)[self.call_positions] = rx
            py.reshape(-1, self.h)[self.call_positions] = ry
            payoff=(1-2*self.a)*self.call_matrices if self.mode=='call' else self.fixed_matrices
            return ((py@payoff.transpose(1, 2)).reshape(-1, self.h)[self.call_positions],
                    -(px@payoff).reshape(-1, self.h)[self.call_positions])
        rx, ry = ranges
        x, y = valid_range(rx), valid_range(ry)
        v = [torch.empty_like(x), torch.empty_like(y)]
        extras=x.new_empty((len(x),9*self.h)) if self.feature_model else None
        for sl, stencil in self.stencils:
            values = stencil(x[sl], y[sl])
            for seat in (0, 1): v[seat][sl] = values[seat]
            if extras is not None:extras[sl]=values[2]
        if self.mode == 'learned':
            mass0, mass1 = y@self.net.deal.T, x@self.net.deal
            m0, m1 = normalize(x*mass0), normalize(y*mass1)
            slot = 0 if need is None else need
            if self.refresh_now:
                # Keep the old exact-CALL input as well as the new half offset.
                px, py = x.new_zeros(self.call_shape), y.new_zeros(self.call_shape)
                px.reshape(-1, self.h)[self.call_positions] = x
                py.reshape(-1, self.h)[self.call_positions] = y
                sign = 1-2*self.a
                c0 = sign*(py@self.call_matrices.transpose(1, 2)).reshape(-1, self.h)[self.call_positions]/mass0.clamp_min(1e-30)
                c1 = -sign*(px@self.call_matrices).reshape(-1, self.h)[self.call_positions]/mass1.clamp_min(1e-30)
                f = self.net.feature_parts(self.leaf_last, x, y, self.a, m0, m1, c0, c1)
                f=torch.cat((f,v[0],v[1]),1)
                if extras is not None:f=torch.cat((f,extras if self.net.feature_arm=='features' else torch.zeros_like(extras)),1)
                self.raw_cache[slot].copy_(self.net.trunk(f))
            v = self.net.compose(self.raw_cache[slot], *v, m0, m1)
        return v[0]*(ry@self.net.deal.T), v[1]*(rx@self.net.deal)

    def leaf_values(self, ranges, need):
        if self.mode in ('call','fixed'): return self.direct_values(ranges, need)
        return super().leaf_values(ranges, need)


class SimpleLeafSearch(RepresentationSearch):
    def __init__(self, *args, mode='half', refresh=4, **kw):
        super().__init__(*args, refresh=refresh, stable_numerics=True, **kw)
        self.engine_type = partial(SimpleLeafEngine, mode=mode, refresh=refresh)

    @torch.no_grad()
    def solve(self,last,actor,x,y,updates,draws=None,values=True,trace=False,**kw):
        if last!=self.t.shape[-1]-1:
            return super().solve(last,actor,x,y,updates,draws,values,trace,**kw)
        # The last claim leaves exactly one legal action. There is no reply
        # dimension to maximize or regret-match, and no search randomness.
        tree=self.tree(last,actor);p=tree.uniform.to(x.dtype).expand(len(x),-1,-1).clone()
        v,_=tree.backup(p,tree.reaches(p,x,y))
        vv=tuple(v[s][:,0]/mass.clamp_min(1e-30) for s,mass in enumerate((y@self.d.T,x@self.d)))
        count=len(set(kw['trace_draws'])) if kw.get('trace_draws') is not None else updates
        tr=p.repeat(count,1,1) if trace else None
        return dict(sampled_policy=p,belief_policy=p,values=vv,trace=tr,belief_trace=tr)


def restricted_gap(engine):
    """Exact best-response gap *inside* the two-action/forced-CALL game."""
    assert engine.mode == 'call'
    engine.correcting=False
    if engine.n==0:return torch.zeros(len(engine.x),device=engine.x.device)
    q0,q1,_=engine.backup()
    x,y=(engine.x,engine.y) if engine.a==0 else (engine.y,engine.x)
    best0=q0.masked_fill(~engine.legal0.bool(),-torch.inf).max(1).values
    best1=q1.masked_fill(~engine.legal1.bool(),-torch.inf).max(2).values.sum(1)
    best1=best1-(x*engine.p0[:,0])@engine.call
    mass=(x*(y@engine.d.T)).sum(1)
    return ((best0*x).sum(1)+(best1*y).sum(1))/mass


class SimplePersistentLeaf:
    """Chunked fresh half offset for deeper trees, with shared payoff storage."""
    def __init__(self,net,last,actor,chunk=2048,learned=True):
        self.net,self.last,self.actor,self.chunk=net,last,actor,chunk
        self.learned=learned;self.cache={};self.parts=[]
        self.call=(net.call_payoff if actor==0 else net.call_payoff.transpose(1,2)).contiguous()
        categories=net.categories[1:net.k+1].argmax(1) if hasattr(net,'feature_arm') else None
        for claim in sorted(set(last.tolist())):
            for ids in torch.where(last==claim)[0].split(chunk):
                self.parts.append((ids,HalfStencil(net.deal,self.call,last[ids],actor,categories,canonical_call=True)))

    def __call__(self,rx,ry,slot=0,refresh=True):
        net=self.net;outputs=[torch.empty_like(rx),torch.empty_like(ry)]
        if self.learned and slot not in self.cache:self.cache[slot]=rx.new_empty((len(rx),2*net.h))
        for ids,stencil in self.parts:
            xx,yy=rx[ids],ry[ids];x,y=valid_range(xx),valid_range(yy)
            values=stencil(x,y);a,b=values[:2]
            if self.learned and stencil.start<net.k-1:
                mass0,mass1=y@net.deal.T,x@net.deal
                m0,m1=normalize(x*mass0),normalize(y*mass1)
                if refresh:
                    # Each group has one public claim; one shared matrix suffices.
                    u=stencil.call[0] if self.actor==0 else -stencil.call[0].T
                    c0=(y@u.T)/mass0.clamp_min(1e-30);c1=-(x@u)/mass1.clamp_min(1e-30)
                    f=net.feature_parts(self.last[ids],x,y,self.actor,m0,m1,c0,c1)
                    f=torch.cat((f,a,b),1)
                    if len(values)==3:
                        f=torch.cat((f,values[2] if net.feature_arm=='features' else torch.zeros_like(values[2])),1)
                    self.cache[slot][ids]=net.trunk(f)
                a,b=net.compose(self.cache[slot][ids],a,b,m0,m1)
            outputs[0][ids]=a*(yy@net.deal.T);outputs[1][ids]=b*(xx@net.deal)
        return tuple(outputs)
