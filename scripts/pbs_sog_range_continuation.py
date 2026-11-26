"""Range-conditioned compact continuations for the explicit CALL/M resolver.

Each frontier receives its OWN compact policy, conditioned on its own pilot
PBS. Reference occupancies are frozen for a backward greedy improvement pass.
This is an approximation, not an equilibrium solve or a safety certificate.
The resulting per-pair terminal payoff is exact for that compact policy.
M is then fixed, and outer regrets/averages reset before the final CFR solve.
"""
import gc
import time
import torch
from scripts.pbs_last_claim_batched import BatchedRangeGames,backward_belief_policy
from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine
from scripts.pbs_sog import SOGSearch,Solution,retain_growth_state,transfer_growth
from scripts.pbs_gsg_search import GSGTree,select_growth


class BackwardWorkspace:
    def __init__(self,d,t,reference,batch,start,graph=True,passes=1):
        self.game=BatchedRangeGames(d,t,batch,start_state=start,initial_policy=reference)
        self.reference=self.game.uniform();self.passes=passes
        self.raw_x=d.new_ones(batch,len(d));self.raw_y=torch.ones_like(self.raw_x)
        self.output=d.new_empty(batch,len(d),len(d));self.graph=None
        self.step()
        if graph and d.is_cuda:
            torch.cuda.synchronize();self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):self.step()

    def step(self):
        self.game.copy_joint(self.raw_x,self.raw_y)
        p=self.reference
        for _ in range(self.passes):p,v=backward_belief_policy(self.game,p)
        self.output.copy_(v[self.game.ids,self.game.actors,self.game.states])

    def run(self,states,actor,x,y):
        self.game.states.copy_(states);self.game.actors.fill_(actor)
        self.raw_x.copy_(x);self.raw_y.copy_(y)
        if self.graph:self.graph.replay()
        else:self.step()
        return self.output


class RangeContinuationService:
    def __init__(self,d,t,reference,*,batch=4,passes=1,graph=True):
        self.d,self.t,self.reference=d,t,reference
        self.batch,self.passes,self.graph=batch,passes,graph
        self.workspaces={}

    def make_workspace(self,start):
        return BackwardWorkspace(self.d,self.t,self.reference,self.batch,start,self.graph,self.passes)

    @torch.no_grad()
    def fill(self,destination,states,actor,x,y,progress=None):
        """Write actor-relative, chance-weighted M without combining PBSs."""
        assert len(states)==len(x)==len(y)==len(destination)
        assert bool(torch.isfinite(x).all() & torch.isfinite(y).all() & (x>=0).all() & (y>=0).all())
        assert bool(((states>=1)&(states<=self.t.shape[-1])).all())
        began=time.perf_counter();compile_s=0.;done=0
        buckets=(states//16*16).clamp_min(1)
        for start in buckets.unique().cpu().tolist():
            ids=torch.where(buckets==start)[0]
            if start not in self.workspaces:
                tic=time.perf_counter()
                self.workspaces[start]=self.make_workspace(start)
                compile_s+=time.perf_counter()-tic
            w=self.workspaces[start]
            for begin in range(0,len(ids),self.batch):
                chosen=ids[begin:begin+self.batch];n=len(chosen)
                padded=torch.cat((chosen,chosen[-1:].expand(self.batch-n)))
                value=w.run(states[padded],actor,x[padded],y[padded])[:n]
                weighted=value*self.d
                destination[chosen]=weighted if actor==0 else -weighted.transpose(1,2)
                done+=n
                if progress and (begin==0 or begin%(32*self.batch)==0 or done==len(states)):
                    progress(dict(stage='range_continuations',completed=done,requested=len(states),
                                  seconds=time.perf_counter()-began,independent_PBS=True))
        if self.d.is_cuda:torch.cuda.synchronize()
        return dict(frontiers=len(states),seconds=time.perf_counter()-began,compile_seconds=compile_s,
                    batch=self.batch,passes=self.passes,belief_rule='reference_policy_occupancy_frozen_during_backward_pass',
                    zero_joint_inputs=int(((((x@self.d)*y).sum(-1))<=0).sum()))


class IndependentChoiceEngine(FastExplicitChoiceEngine):
    def __init__(self,*args,net,**kwargs):
        super().__init__(*args,net=net,**kwargs)
        lasts=self.tree.lasts[self.tree.boundary].expand(self.batch,-1).reshape(-1)
        self.continuation=net.call_payoff[lasts].clone()

    def leaf_actions(self,rx,ry,p,seat):
        actor=self.tree.actor;own,other=(rx,ry) if actor==0 else (ry,rx)
        leaf=self.choice_leaf
        if seat==actor:
            vc=torch.empty_like(other)
            for ids,exact,_ in leaf.groups:vc[ids]=other[ids]@exact.T
            vl=torch.bmm(self.continuation,other[:,:,None]).squeeze(-1)
            q=torch.stack((vc,vl),1)
            return (q*p).sum(1),q
        value=-torch.bmm((own*p[:,1])[:,None],self.continuation).squeeze(1)
        for ids,exact,_ in leaf.groups:value[ids]-=(own[ids]*p[ids,0])@exact
        return value,None


class RangeContinuationSearch(SOGSearch):
    def __init__(self,*args,service,pilot_updates=16,**kw):
        super().__init__(*args,**kw);self.service=service;self.pilot_updates=pilot_updates

    @torch.no_grad()
    def solve(self,history,x,y,*,summary=None,updates=None,grow=True):
        assert len(x)==1,'This policy service currently resolves one anchor at a time'
        began=time.perf_counter();last=history.bit_length()-1;actor=history.bit_count()%2
        if summary is not None:
            assert summary.history==history
            roots=[torch.ones_like(x)/x.shape[-1],torch.ones_like(y)/y.shape[-1]]
            roots[summary.seat]=summary.own;x,y=roots
        protected=summary.seat if summary is not None else None
        optout=summary.opponent_value if summary is not None else None
        remaining=self.t.shape[-1]-last-1;terminal=remaining<=self.terminal_cutoff
        depth=max(2,2*((remaining+1)//2)) if terminal else 2
        passes=self.passes if grow and not terminal and self.extra_edges else 0
        extensions=[];used=0;previous=None;stages=[]
        for stage in range(passes+1):
            tree=GSGTree(self.t.shape[-1],last,actor,self.d.device,depth,extensions)
            e=FastExplicitChoiceEngine(tree,self.d,self.t,net=self.net,protected=protected,graph=self.graph)
            e.compile(x,y,optout)
            if previous is not None:transfer_growth(previous,e);del previous;previous=None
            if stage==passes:break
            e.advance(self.selection_updates)
            p,reach,v,br=e.inspect();ids=tree.boundary
            mass=((reach[0][:,ids]@self.d)*reach[1][:,ids]).sum(-1)
            mass=mass+.01*mass.sum(1,keepdim=True)/max(1,len(ids))
            new,cost,detail=select_growth(tree,mass,torch.zeros_like(mass),self.extra_edges*(stage+1)//passes-used,self.max_depth,share=0.)
            stages.append(dict(edges=tree.e,added=cost,**detail));extensions.extend(new);used+=cost
            del p,reach,v,br,mass
            if not new:break
            previous=retain_growth_state(e);e.close();del e;gc.collect()
        range_metrics=None
        if len(tree.boundary):
            e.advance(self.pilot_updates)
            # Beliefs from this resolve's own gadget/game, never D1's posterior.
            p,reach,_,_=e.inspect();ids=tree.boundary
            rx=reach[0][0,ids].clone();ry=reach[1][0,ids].clone()
            del p,reach;e.close();del e;gc.collect()
            e=IndependentChoiceEngine(tree,self.d,self.t,net=self.net,protected=protected,graph=self.graph)
            e.compile(x,y,optout)
            range_metrics=self.service.fill(e.continuation,tree.lasts[ids]+1,actor,rx,ry,
                (lambda row:self.progress(dict(history=str(history),**row))) if self.progress else None)
            del rx,ry
            # Fresh outer regrets and averages for this newly frozen leaf game.
            e.configure(x,y,optout)
        count=updates or self.updates
        for begin in range(0,count,128):
            e.advance(min(128,count-begin))
            if self.progress:self.progress(dict(stage='range_policy_search',history=str(history),edges=tree.e,
                update=min(begin+128,count),updates=count,seconds=time.perf_counter()-began))
        e.close();q=Solution(e,history,protected)
        q.metrics=dict(seconds=time.perf_counter()-began,edges=tree.e,nodes=tree.n,updates=int(e.counter),
                       terminal=terminal,stages=stages,range_continuation=range_metrics)
        entering=e.entered(average=True);joint=((entering[0]@self.d)*entering[1]).sum(-1)
        brsum=sum((q.br[s][:,0]*entering[s]).sum(-1) for s in (0,1))
        q.metrics['entered_leaf_game_gap_mean']=float((brsum/joint.clamp_min(1e-30)).mean())
        if protected is not None:
            prior=((e.base[0]@self.d)*e.base[1]).sum(-1)
            q.metrics['guard_entry_mean']=float((joint/prior.clamp_min(1e-30)).mean())
        return q
