"""Exact two-claim decomposition reference, before offloading/compression.

This intentionally keeps small test partitions resident. It establishes the
global alternating-update and averaging contract for a later storage backend.
No independent subgame normalization or extra local updates are performed.
"""
import torch
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_continuation_game_engine import ContinuationGameEngine, _game_inputs, _game_outputs
from scripts.pbs_large_choice import tr


class HalfPassEngine(ContinuationGameEngine):
    collect_average = True
    game_matmul_config = None
    fast_cf = False

    def counterfactual_reaches(self,p,ones,opponent):
        """No played-policy sums: this half-pass consumes only opponent reach."""
        from scripts.pbs_large_choice import _reach
        r=list(self._workspace()[:2]);r[opponent][:,0]=ones[opponent]
        tree=self.tree;h=self.hands[opponent]
        for level,(parent,child,local) in zip(tree.levels,self.level_maps):
            if not len(parent):continue
            size=self.batch*len(parent)*h
            _reach[(tr.cdiv(size,256),)](r[opponent],p[opponent],parent,child,local,
                len(parent),tree.n,p[opponent].shape[1],h,opponent==level['actor'],size,256,
                enable_fp_fusion=False)
        return r

    def discard_average_storage(self):
        """A replay pass recovers these exactly from the upper-policy trace."""
        self.collect_average=False
        self.sums=[self.d.new_empty(0),self.d.new_empty(0)]
        self.choice_sum=self.d.new_empty(0);self.response_sum=self.d.new_empty(0)

    def _accumulate(self,reaches,weight):
        if self.collect_average:
            from scripts.pbs_large_choice import _average
            counter=getattr(self,'average_counter',self.counter)
            for seat in (0,1):
                p=self.p[seat];size=p.numel()
                if size:
                    _average[(tr.cdiv(size,256),)](self.sums[seat],p,reaches[seat],
                        self.tree.parents[seat],self.gadget_p,counter,p.shape[1],self.tree.n,
                        p.shape[2],False,size,256,enable_fp_fusion=False)

    def _fused_leaves(self,reaches,seat,value):
        count,h,actor=len(self.tree.boundary),len(self.d),self.tree.actor
        if self.response_workspace is None:
            rows=min(self.leaf_rows,max(len(ids) for ids,_,_ in self.choice_leaf.groups))
            self.response_workspace=[self.d.new_empty(5*rows*h) for _ in range(2)]
        for group,(ids,_,_) in enumerate(self.choice_leaf.groups):
            for begin in range(0,len(ids),self.leaf_rows):
                ii=ids[begin:begin+self.leaf_rows];n=len(ii)
                inp=self.response_workspace[0][:5*n*h].view(5,n,h)
                q=self.response_workspace[1][:5*n*h].view(5,n,h)
                _game_inputs[(tr.cdiv(n*h,256),)](reaches[actor],reaches[1-actor],self.choice_reg,self.choice_sum,
                    self.response_reg,self.response_sum,ii,self.tree.boundary,getattr(self,'average_counter',self.counter),inp,count,self.tree.n,h,n,
                    seat==actor,self.collect_average and seat==0,256,enable_fp_fusion=False)
                if self.game_matmul_config is None:
                    torch.bmm(inp,self.response_packed[group][0 if seat==actor else 1],out=q)
                else:
                    from scripts.pbs_game_matmul import game_bmm
                    game_bmm(inp,self.response_packed[group][0 if seat==actor else 1],q,self.game_matmul_config)
                _game_outputs[(tr.cdiv(n*h,256),)](q,self.choice_reg if seat==actor else self.response_reg,
                    ii,self.tree.boundary,value,count,self.tree.n,h,n,seat==actor,torch.finfo(self.d.dtype).eps,256,
                    enable_fp_fusion=False)

    @torch.no_grad()
    def half_pass(self, seat, roots, prefix, *, frontier_values=None, overrides=None):
        if self.protected is not None:
            raise ValueError('Partition reference is the unprotected opening')
        if not self.fused or not self.inline_regret:
            raise ValueError('This reference requires the fused CUDA engine')
        self.updating = True
        try:
            only_cf=self.fast_cf and not self.collect_average
            r = self.counterfactual_reaches(self.p,self.ones,1-seat) if only_cf else self.reaches(self.p, *self.ones)
            if seat == 0 and self.collect_average:
                # Real-action averages exclude root chance weights. Prefix
                # own reach DOES matter, and must survive partitioning.
                for s in (0,1):
                    r[s].mul_(prefix[s][:,None])
                self._accumulate(r, self.counter+1)
                # Avoid dividing by potentially zero prefix reach.
                r = self.reaches(self.p, *self.ones)
            for s in ((1-seat,) if only_cf else (0,1)):
                r[s].mul_(roots[s][:,None])
            v = self._workspace()[2]
            if frontier_values is None:
                self.leaves(r, seat, initial_values=v)
            else:
                v[:,self.tree.boundary] = frontier_values
            if overrides is not None:
                batches,nodes,child_values=overrides
                v[batches,nodes]=child_values
            values, q = self.backup(self.p, r, seat, None, initial_values=v)
            assert q is None
            self.value_sum[seat].add_((getattr(self,'average_counter',self.counter)+1)*values[:,0])
            return values[:,0].clone()
        finally:
            self.updating = False


class PartitionReference:
    def __init__(self, d, truth, net, depth, x, y, *, last=-1, actor=0, record=False, averages=True):
        assert depth >= 4 and depth % 2 == 0
        self.d, self.truth, self.net = d, truth, net
        self.last, self.actor, self.depth = last, actor, depth
        self.roots = [x.clone(), y.clone()]
        self.top = self.make(last, actor, 2, x, y)
        self.parts = []
        for node in self.top.tree.boundary.cpu().tolist():
            history = self.top.tree.masks[node]
            local_last = int(self.top.tree.lasts[node])
            e = self.make(local_last, actor, depth-2, x, y)
            self.parts.append((node,history,e))
        self.counter = 0
        self.trace=[] if record else None
        if not averages:
            for _,_,e in self.parts:e.discard_average_storage()

    def make(self,last,actor,depth,x,y):
        tr = LargeTree(self.truth.shape[-1],last,actor,self.d.device,depth,[])
        e = HalfPassEngine(tr,self.d,self.truth,len(x),net=self.net,graph=False)
        e.compile(x,y)
        return e

    @torch.no_grad()
    def advance(self, count):
        top = self.top
        for _ in range(count):
            for seat in (0,1):
                prefix = top.reaches(top.p,*top.ones)
                pref = [r[:,top.tree.boundary].clone() for r in prefix]
                if self.trace is not None:
                    self.trace.append([p.cpu() for p in pref])
                values = self.d.new_empty(len(self.roots[0]),len(self.parts),len(self.d))
                for i,(_,_,e) in enumerate(self.parts):
                    own = [r[:,i] for r in pref]
                    roots = [r*p for r,p in zip(self.roots,own)]
                    values[:,i] = e.half_pass(seat,roots,own)
                top.half_pass(seat,self.roots,top.ones,frontier_values=values)
            top.counter.add_(1)
            for _,_,e in self.parts:
                e.counter.add_(1)
            self.counter += 1

    def close(self):
        self.top.close()
        for _,_,e in self.parts:
            e.close()


def mapped_state(reference, full):
    """Pair each partition's rows with the corresponding monolithic rows."""
    full_edges = [{(full.tree.masks[int(full.tree.parent[e])],int(full.tree.column[e])):i
                   for i,e in enumerate(full.tree.seat_edges[s].cpu().tolist())} for s in (0,1)]
    full_leaf = {full.tree.masks[n]:i for i,n in enumerate(full.tree.boundary.cpu().tolist())}
    pairs=[]
    engines=[(0,reference.top)]+[(h,e) for _,h,e in reference.parts]
    for history,e in engines:
        shift=e.tree.last-reference.last
        masks=[history|(m<<shift) for m in e.tree.masks]
        for seat in (0,1):
            ids=[full_edges[seat][(masks[int(e.tree.parent[edge])],int(e.tree.column[edge]))]
                 for edge in e.tree.seat_edges[seat].cpu().tolist()]
            for name in ('reg','sums','p'):
                pairs.append((f'{history}:{name}{seat}',getattr(e,name)[seat],getattr(full,name)[seat][:,ids]))
        if e is not reference.top and len(e.tree.boundary):
            ids=[full_leaf[masks[n]] for n in e.tree.boundary.cpu().tolist()]
            for name in ('choice_reg','response_reg','choice_sum','response_sum'):
                # Tests use batch 1; general partition machinery supports batch.
                assert e.batch==1
                pairs.append((f'{history}:{name}',getattr(e,name),getattr(full,name)[ids]))
    return pairs
