"""Experimental deterministic average-policy growing resolver.

This is SoG-inspired, not a reproduction: alternating CFR+, deterministic
reach/deviation growth, no learned PUCT head, and an unregularized root gadget.
Counterfactual values include deck compatibility. No scoring posterior or
private hand is accepted by the search API. Full private support is retained.
"""
from dataclasses import dataclass
from types import SimpleNamespace
import gc
import time
import torch
from scripts.pbs_gsg_search import GSGTree, select_growth
from scripts.pbs_repair_search import RepairEngine
from scripts.pbs18_value_v2 import valid_range


class BatchedSOGLeaf:
    """Group exact-call matmuls, but batch neural work across ALL claim groups.

    No [frontier,hand,hand] payoff tensor. Only [frontier,feature] storage;
    chunk the neural forward separately. Public topology is fixed per engine.
    """
    grouped=False
    def __init__(self,net,last,actor,chunk,call_batch=True):
        self.net,self.last,self.actor,self.chunk=net,last,actor,chunk
        if getattr(net,'baseline_kind','call')!='call':raise ValueError('This leaf service requires the CALL residual model')
        self.groups=[(torch.where(last==c)[0],net.call_payoff[c]) for c in last.unique().tolist()]
        width=max((len(ids) for ids,_ in self.groups),default=0)
        self.padded_shape=(len(self.groups),width,len(net.deal))
        self.call_batch=call_batch and bool(len(last)) and len(self.groups)*width<=2.5*len(last)
        if self.call_batch:
            self.positions=torch.empty_like(last)
            for group,(ids,_) in enumerate(self.groups):self.positions[ids]=group*width+torch.arange(len(ids),device=last.device)
            self.payoffs=torch.stack([u for _,u in self.groups])
        self.cache={};self.fresh=True;self.slot=0

    def value(self,rx,ry,seat):
        from scripts.pbs18_core import normalize
        net=self.net;x,y=valid_range(rx),valid_range(ry)
        m0raw,m1raw=y@net.deal.T,x@net.deal
        m0,m1=normalize(x*m0raw),normalize(y*m1raw)
        c0,c1=torch.empty_like(x),torch.empty_like(y);sign=1-2*self.actor
        if self.call_batch:
            px=x.new_zeros(self.padded_shape);py=y.new_zeros(self.padded_shape)
            px.reshape(-1,x.shape[-1])[self.positions]=x
            py.reshape(-1,y.shape[-1])[self.positions]=y
            c0=sign*torch.bmm(py,self.payoffs.transpose(1,2)).reshape(-1,x.shape[-1])[self.positions]/m0raw.clamp_min(1e-30)
            c1=-sign*torch.bmm(px,self.payoffs).reshape(-1,x.shape[-1])[self.positions]/m1raw.clamp_min(1e-30)
        else:
            for ids,u in self.groups:
                c0[ids]=sign*(y[ids]@u.T)/m0raw[ids].clamp_min(1e-30)
                c1[ids]=-sign*(x[ids]@u)/m1raw[ids].clamp_min(1e-30)
        if self.fresh or self.slot not in self.cache:
            residual=torch.empty(len(x),2*x.shape[1],device=x.device,dtype=x.dtype)
            for start in range(0,len(x),self.chunk):
                sl=slice(start,start+self.chunk)
                residual[sl]=net.trunk(net.feature_parts(self.last[sl],x[sl],y[sl],self.actor,
                                                       m0[sl],m1[sl],c0[sl],c1[sl]))
            self.cache[self.slot]=residual
        raw=self.cache[self.slot]
        values=net.compose(raw,c0,c1,m0,m1) if hasattr(net,'compose') else net.project(raw+torch.cat((c0,c1),1),m0,m1)
        mass=ry@net.deal.T if seat==0 else rx@net.deal
        return values[seat]*mass


@dataclass
class ResolveSummary:
    history: int
    seat: int
    own: torch.Tensor
    opponent_value: torch.Tensor


class SOGEngine(RepairEngine):
    """CFR+ in the enter/terminate game; gadget and tree are solved together.

    Gadget chance uses a uniform opponent factor; compatibility with our own
    range gives the opponent's chance distribution. Its follow probability
    supplies the opponent factor within the subgame. Never normalize follow:
    that would change its tradeoff against the terminate action.
    """
    def __init__(self, tree, d, truth, batch=1, *, net=None, refresh=1,
                 graph=True, leaf_chunk=16384, protected=None,fused_leaf=True,call_batch=True):
        # Do not construct RectHalfLeaf and immediately discard it when using
        # a network. That initializer clones a triangle of future payoff
        # matrices per latest-claim group (~hundreds of MiB at early roots).
        from bisect import bisect_left
        from scripts.pbs_rectangular_search import RectHalfLeaf
        from scripts.pbs_repair_search import LearnedRectLeaf
        self.tree,self.d,self.truth,self.batch=tree,d,truth,batch
        self.hands=tuple(d.shape);self.x=d.new_zeros(batch,d.shape[0]);self.y=d.new_zeros(batch,d.shape[1])
        self.ones=(torch.ones_like(self.x),torch.ones_like(self.y))
        self.p=[d.new_empty(batch,len(tree.seat_edges[s]),self.hands[s]) for s in (0,1)]
        self.reg=[torch.zeros_like(p) for p in self.p];self.sums=[torch.zeros_like(p) for p in self.p]
        self.counter=d.new_zeros(());self.u=(2*truth.permute(2,0,1)-1)*d[None]
        self.graph_requested,self.graph,self.graph_seconds=graph,None,0.
        self.graphs={};self.average_leaves=False;self.refresh=refresh;self.fresh=True
        self.learned=net is not None;self.correcting=False
        last=tree.lasts[tree.boundary].expand(batch,-1).reshape(-1)
        if net is not None:
            if fused_leaf:self.leaf=BatchedSOGLeaf(net,last,tree.actor,leaf_chunk,call_batch)
            else:
                mapping=dict(p1=torch.arange(d.shape[0],device=d.device),p2=torch.arange(d.shape[1],device=d.device))
                self.leaf=LearnedRectLeaf(net,last,tree.actor,mapping,leaf_chunk);self.leaf.setup_groups(truth)
        else:self.leaf=RectHalfLeaf(d,truth,last,tree.actor,leaf_chunk)
        self.backup_chunks=[]
        for level in tree.levels:
            edges=level['edges']
            if not len(edges):self.backup_chunks.append([]);continue
            first=int(edges[0]);end=int(edges[-1])+1
            starts=tree.offsets[level['active_nodes']].cpu().tolist()+[end];parts=[];begin=first
            while begin<end:
                stop=starts[bisect_left(starts,min(begin+8192,end))]
                parts.append(slice(begin-first,stop-first));begin=stop
            self.backup_chunks.append(parts)
        self.protected=protected
        self.base=[torch.zeros_like(self.x),torch.zeros_like(self.y)]
        self.gadget_reg=d.new_zeros(batch,2,self.hands[1-protected if protected is not None else 0])
        self.gadget_p=torch.full_like(self.gadget_reg,.5)
        self.gadget_sum=torch.zeros_like(self.gadget_reg)
        self.optout=self.gadget_reg[:,0].clone()
        self.value_sum=[torch.zeros_like(self.x),torch.zeros_like(self.y)]

    def reset(self,x,y):
        super().reset(x,y)
        for dst,src in zip(self.base,(x,y)):dst.copy_(src)
        self.gadget_reg.zero_();self.gadget_p.fill_(.5);self.gadget_sum.zero_()
        for v in self.value_sum:v.zero_()

    def configure(self,x,y,optout=None):
        self.reset(x,y)
        if self.protected is not None:
            if optout is None:raise ValueError('Missing opponent opt-out values')
            self.optout.copy_(optout)
        elif optout is not None:raise ValueError('Unprotected query has no opt-out')

    def entered(self,average=False):
        roots=list(self.base)
        if self.protected is not None:
            p=self.gadget_sum/self.gadget_sum.sum(1,keepdim=True).clamp_min(1e-30) if average else self.gadget_p
            roots[1-self.protected]=roots[1-self.protected]*p[:,1]
        return roots

    def step(self,observer=None):
        tr=self.tree;weight=self.counter+1
        for seat in (0,1):
            # Alternate subgame updates; update gadget with its owner's update.
            roots=self.entered()
            reaches=self.reaches(self.p,*self.ones)
            if seat==0:
                for s in (0,1):
                    factor=self.gadget_p[:,1,None,:] if self.protected is not None and s!=self.protected else 1.
                    self.sums[s].add_(weight*reaches[s][:,tr.parents[s]]*self.p[s]*factor)
                self.gadget_sum.add_(weight*self.gadget_p)
                if hasattr(self,'accumulate_frontier_average'):
                    self.accumulate_frontier_average(reaches,weight)
            for s in (0,1):reaches[s].mul_(roots[s][:,None])
            leaves=self.leaves(reaches,seat) if len(tr.boundary) else None
            values,q=self.backup(self.p,reaches,seat,leaves)
            self.value_sum[seat].add_(weight*values[:,0])
            if self.protected is not None and seat!=self.protected:
                compat=self.base[self.protected]@ (self.d if self.protected==0 else self.d.T)
                gq=torch.stack((self.optout*compat,values[:,0]),1)
                gd=gq-gq[:,:1]
                ga=gd-(gd*self.gadget_p).sum(1,keepdim=True)/self.gadget_p.sum(1,keepdim=True)
                ga=torch.where(ga.abs()>8*torch.finfo(gq.dtype).eps*gq.abs().amax(1,keepdim=True),ga,0.)
                self.gadget_reg.add_(ga).clamp_min_(0)
                total=self.gadget_reg.sum(1,keepdim=True)
                self.gadget_p.copy_(torch.where(total>0,self.gadget_reg/total.clamp_min(1e-30),.5))
            # Center before reductions, to limit cancellation near indifference.
            delta=q-q[:,tr.anchor[seat]]
            z=q.new_zeros(self.batch,len(tr.decision_nodes[seat]),self.hands[seat])
            z.index_add_(1,tr.decision_parent[seat],delta*self.p[seat])
            mass=torch.zeros_like(z);mass.index_add_(1,tr.decision_parent[seat],self.p[seat])
            advantage=delta-(z/mass.clamp_min(torch.finfo(q.dtype).tiny))[:,tr.decision_parent[seat]]
            scale=torch.zeros_like(z)
            scale.scatter_reduce_(1,tr.decision_parent[seat][None,:,None].expand_as(q),q.abs(),reduce='amax',include_self=True)
            advantage=torch.where(advantage.abs()>8*torch.finfo(q.dtype).eps*scale[:,tr.decision_parent[seat]],advantage,0.)
            self.reg[seat].add_(advantage).clamp_min_(0)
            self.p[seat].copy_(self.normalize(self.reg[seat],seat))
        self.counter.add_(1)

    @torch.no_grad()
    def advance(self,updates):
        start=int(self.counter)
        for it in range(start,start+updates):
            self.fresh=it%self.refresh==0
            if self.graphs:self.graphs[self.fresh if self.learned else True].replay()
            else:self.step()

    def compile(self,x,y,optout=None):
        # Parent graph warmup calls reset(); opt-out is a stable input buffer.
        if optout is not None:self.optout.copy_(optout)
        self.prepare_graph(x,y)
        self.configure(x,y,optout)

    @torch.no_grad()
    def inspect(self):
        """Average policy, reach and fixed-frontier opponent BR values.

        BR is exact only for a terminal tree. Else it is a BR in the frozen
        learned-leaf game; do not advertise a global safety certificate.
        """
        self.fresh=True;p=self.average();roots=self.entered(average=True)
        reach=self.reaches(p,*roots);values=[];br=[]
        for s in (0,1):
            leaves=self.leaves(reach,s) if len(self.tree.boundary) else None
            values.append(self.backup(p,reach,s,leaves)[0])
            br.append(self.backup(p,reach,s,leaves,best_response=True)[0])
        return p,reach,values,br


@torch.no_grad()
def retain_growth_state(engine):
    """Only these tensors survive a tree expansion; averaging restarts."""
    return SimpleNamespace(tree=engine.tree,reg=engine.reg,
        gadget_reg=engine.gadget_reg,gadget_p=engine.gadget_p)


@torch.no_grad()
def transfer_growth(old,new):
    """Keep regrets. Restart averaging on changed topology, never mix tables.

    Resetting just the average avoids attributing historical policies to nodes
    that were previously value leaves. The final fixed-tree phase determines
    the played policy; retained regrets warm-start it. Explicit SoG deviation.
    """
    for seat in (0,1):
        ids={(old.tree.masks[int(old.tree.parent[e])],int(old.tree.column[e])):i
             for i,e in enumerate(old.tree.seat_edges[seat].cpu().tolist())}
        pairs=[(ids[key],i) for i,e in enumerate(new.tree.seat_edges[seat].cpu().tolist())
               if (key:=(new.tree.masks[int(new.tree.parent[e])],int(new.tree.column[e]))) in ids]
        if pairs:
            a,b=zip(*pairs);new.reg[seat][:,list(b)]=old.reg[seat][:,list(a)]
        new.p[seat].copy_(new.normalize(new.reg[seat],seat))
    new.gadget_reg.copy_(old.gadget_reg);new.gadget_p.copy_(old.gadget_p)


class Solution:
    def __init__(self,engine,history,protected):
        self.e,self.history,self.protected=engine,history,protected
        self.p,self.reach,self.values,self.br=engine.inspect()
        self.index={history|(m<<(engine.tree.last+1)):i for i,m in enumerate(engine.tree.masks)}

    def node(self,history):return self.index[int(history)]

    def rows(self,history):
        e=self.e;n=self.node(history);s=int(e.tree.actors[n])
        ids=torch.arange(int(e.tree.offsets[n]),int(e.tree.offsets[n]+e.tree.degrees[n]),device=e.d.device)
        if not len(ids):raise ValueError('Requested unexpanded frontier policy')
        full=e.d.new_zeros(e.batch,e.hands[s],e.tree.k+1)
        full[:,:,e.tree.column[ids]]=self.p[s][:,e.tree.local[ids]].transpose(1,2)
        return full

    def summary(self,after_our_action,seat):
        n=self.node(after_our_action);e=self.e
        own=self.reach[seat][:,n]
        compat=own@(e.d if seat==0 else e.d.T)
        value=self.br[1-seat][:,n]/compat.clamp_min(1e-30)
        return ResolveSummary(int(after_our_action),seat,valid_range(own).clone(),value.clone())

    def labels(self):
        e=self.e
        if self.protected is not None:raise ValueError('Gadget values are not unconstrained PBS labels')
        masses=(e.base[1]@e.d.T,e.base[0]@e.d)
        w=e.counter*(e.counter+1)/2
        return tuple(e.value_sum[s]/w/masses[s].clamp_min(1e-30) for s in (0,1))

    def queries(self,count=16,generator=None):
        """Sample actual final-inspection network inputs; half reach, half uniform.

        These are final-average frontier queries, not claimed to cover the
        whole within-solve iterate distribution. Recursive teachers add more.
        """
        e=self.e;ii=e.tree.boundary
        if not len(ii):return []
        rx,ry=(r[:,ii].reshape(-1,r.shape[-1]) for r in self.reach)
        mass=((rx@e.d)*ry).sum(-1);prob=.5*mass/mass.sum().clamp_min(1e-30)+.5/len(mass)
        ids=torch.multinomial(prob,count,replacement=True,generator=generator)
        lasts=e.tree.lasts[ii].expand(e.batch,-1).reshape(-1)
        return [dict(last=int(lasts[i]),actor=e.tree.actor,x=valid_range(rx[i:i+1]).cpu(),
                     y=valid_range(ry[i:i+1]).cpu(),source='search_frontier') for i in ids]

    def root_query(self):
        # An unconstrained teacher labels this input. Never use the gadget's
        # root payoff as an unconstrained value target.
        return [dict(last=self.e.tree.last,actor=self.e.tree.actor,
            x=valid_range(self.reach[0][:,0]).cpu(),y=valid_range(self.reach[1][:,0]).cpu(),
            source='visited_anchor')]


class SOGSearch:
    def __init__(self,d,truth,net=None,*,updates=256,selection_updates=16,
                 passes=2,extra_edges=4096,max_depth=8,refresh=1,
                 leaf_chunk=16384,terminal_cutoff=10,graph=True,progress=None):
        self.d,self.t,self.net=d,truth,net
        self.updates,self.selection_updates,self.passes=updates,selection_updates,passes
        self.extra_edges,self.max_depth=extra_edges,max_depth
        self.refresh,self.leaf_chunk,self.terminal_cutoff,self.graph=refresh,leaf_chunk,terminal_cutoff,graph
        self.progress=progress

    @torch.no_grad()
    def solve(self,history,x,y,*,summary=None,updates=None,grow=True):
        last=history.bit_length()-1;actor=history.bit_count()%2
        if summary is not None:
            assert history==summary.history
            roots=[torch.ones_like(x)/x.shape[-1],torch.ones_like(y)/y.shape[-1]]
            roots[summary.seat]=summary.own
            x,y=roots
        protected=summary.seat if summary is not None else None
        optout=summary.opponent_value if summary is not None else None
        remaining=self.t.shape[-1]-last-1
        terminal=remaining<=self.terminal_cutoff
        depth=2*((remaining+1)//2) if terminal else 2
        depth=max(2,depth);extensions=[];old=None;used=0;stages=[]
        start=time.perf_counter()
        passes=self.passes if grow and not terminal else 0
        for stage in range(passes+1):
            tree=GSGTree(self.t.shape[-1],last,actor,self.d.device,depth,extensions)
            e=SOGEngine(tree,self.d,self.t,len(x),net=self.net,refresh=self.refresh,
                        protected=protected,graph=self.graph,leaf_chunk=self.leaf_chunk)
            e.compile(x,y,optout)
            if old is not None:
                transfer_growth(old,e);del old;gc.collect()
            count=(updates or self.updates) if stage==passes else self.selection_updates
            for begin in range(0,count,128):
                e.advance(min(128,count-begin))
                if self.progress:self.progress(dict(history=str(history),batch=len(x),last=last,
                    growth_stage=stage,edges=tree.e,update=min(begin+128,count),updates=count,
                    seconds=time.perf_counter()-start))
            if stage==passes:break
            # Rank under entering average distribution, not a scoring posterior.
            p,reach,values,br=e.inspect();ids=tree.boundary
            mass=((reach[0][:,ids]@self.d)*reach[1][:,ids]).sum(-1)
            # Include an exploration floor; exact deviation ranking is optional
            # follow-up, not claimed as implemented by this first version.
            mass=mass+.01*mass.sum(1,keepdim=True)/max(1,len(ids))
            new,cost,detail=select_growth(tree,mass,torch.zeros_like(mass),
                self.extra_edges*(stage+1)//max(1,passes)-used,self.max_depth,share=0.)
            extensions.extend(new);used+=cost
            stages.append(dict(edges=tree.e,added=cost,updates=count,**detail))
            del p,reach,values,br
            if not new:break
            old=retain_growth_state(e);e.close();del e;gc.collect()
        # If no affordable expansion remained, still give the final solve its budget.
        if stage<passes:e.advance(updates or self.updates)
        e.close()
        result=Solution(e,history,protected)
        result.metrics=dict(seconds=time.perf_counter()-start,edges=tree.e,
            nodes=tree.n,updates=int(e.counter),stages=stages,terminal=terminal)
        entering=e.entered(average=True)
        joint=((entering[0]@self.d)*entering[1]).sum(-1)
        brsum=sum((result.br[s][:,0]*entering[s]).sum(-1) for s in (0,1))
        result.metrics['entered_leaf_game_gap_mean']=float((brsum/joint.clamp_min(1e-30)).mean())
        if protected is not None:
            prior=((e.base[0]@self.d)*e.base[1]).sum(-1)
            result.metrics['guard_entry_mean']=float((joint/prior.clamp_min(1e-30)).mean())
        return result


class PolicyBlock:
    """CPU cache of one deterministic solve, with no engine/network references."""
    def __init__(self,solution,seat):
        e=solution.e;tr=e.tree;self.seat=seat;self.k=tr.k
        self.history=solution.history;self.index=solution.index
        self.actors=tr.actors.cpu();self.offsets=tr.offsets.cpu();self.degrees=tr.degrees.cpu()
        self.columns=tr.column.cpu();self.local=tr.local.cpu()
        self.p=solution.p[seat].cpu()
        own=solution.reach[seat]
        mass=own@(e.d if seat==0 else e.d.T)
        self.bounds=(solution.br[1-seat]/mass.clamp_min(1e-30)).cpu()
        self.own=(own/own.sum(-1,keepdim=True).clamp_min(1e-30)).cpu()
        self.metrics=solution.metrics

    def rows(self,history):
        n=self.index[history];assert int(self.actors[n])==self.seat
        start=int(self.offsets[n]);stop=start+int(self.degrees[n])
        if start==stop:raise ValueError('Policy query at unexpanded node')
        out=self.p.new_zeros(self.p.shape[-1],self.k+1)
        out[:,self.columns[start:stop]]=self.p[0,self.local[start:stop]].T
        return out

    def summary(self,history,device):
        n=self.index[history]
        return ResolveSummary(history,self.seat,self.own[:,n].to(device),self.bounds[:,n].to(device))


class SOGPolicy:
    """All-hand query API. One anchor solve covers ALL opponent sibling replies.

    The anchor is the state immediately following our previous action. It is
    intentionally independent of which opponent reply was observed. This makes
    D1 sibling queries reuse the exact same solve rather than a surrogate.
    """
    def __init__(self,search,seat,opening=None,max_blocks=16,on_query=None):
        from collections import OrderedDict
        self.search,self.seat,self.max_blocks=search,seat,max_blocks
        self.blocks=OrderedDict();self.rows_cache=OrderedDict();self.on_query=on_query
        self.seconds=0.;self.solves=0
        if opening is None:
            x=search.d.new_ones(1,len(search.d))/len(search.d)
            opening=search.solve(0,x,x)
        if isinstance(opening,PolicyBlock):
            assert opening.seat==seat
            self.opening=opening
        else:self.opening=PolicyBlock(opening,seat)

    @torch.no_grad()
    def block(self,history):
        if history.bit_count()<2:return self.opening
        cs=[i for i in range(history.bit_length()) if history>>i&1]
        anchor=history^(1<<cs[-1])
        if anchor in self.blocks:
            self.blocks.move_to_end(anchor);return self.blocks[anchor]
        previous=anchor^(1<<cs[-2])
        parent=self.block(previous)
        summary=parent.summary(anchor,self.search.d.device)
        uniform=self.search.d.new_ones(1,len(self.search.d))/len(self.search.d)
        result=self.search.solve(anchor,uniform,uniform,summary=summary)
        block=PolicyBlock(result,self.seat)
        if self.on_query:self.on_query(result.root_query()+result.queries(16))
        self.seconds+=result.metrics['seconds'];self.solves+=1
        self.blocks[anchor]=block
        while len(self.blocks)>self.max_blocks:self.blocks.popitem(last=False)
        del result;gc.collect()
        return block

    def tensor_probabilities(self,histories,actor):
        assert actor==self.seat
        rows=[]
        for h in map(int,histories):
            assert h.bit_count()%2==actor
            if h.bit_length()==self.search.t.shape[-1]:
                p=self.search.d.new_zeros(len(self.search.d),self.search.t.shape[-1]+1);p[:,0]=1
            elif h in self.rows_cache:p=self.rows_cache[h]
            else:
                p=self.block(h).rows(h)
                self.rows_cache[h]=p
                while len(self.rows_cache)>1024:self.rows_cache.popitem(last=False)
            rows.append(p.to(self.search.d.device))
        return torch.stack(rows)
