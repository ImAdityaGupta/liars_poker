"""An explicit two-action frontier game, including its CFR regrets/average.

The actor can CALL or take a fixed learned matrix payoff. Unlike querying an
instantaneous best-choice oracle, the continuation's behavior is accumulated
with its own realization reach. This is an isolated model-class diagnostic.
"""
import torch
from scripts import pbs_sog as sog
from scripts.pbs_sog_matrix_value import ChoiceMatrixLeaf


class ExplicitChoiceEngine(sog.SOGEngine):
    def __init__(self,tree,d,truth,batch=1,*,net,**kwargs):
        super().__init__(tree,d,truth,batch,net=net,**kwargs)
        self.choice_leaf=ChoiceMatrixLeaf(net,tree.lasts[tree.boundary].expand(batch,-1).reshape(-1),tree.actor)
        shape=(batch*len(tree.boundary),2,len(d))
        self.choice_reg=d.new_zeros(shape)
        self.choice_p=d.new_full(shape,.5)
        self.choice_sum=d.new_zeros(shape)
        self.learned=False
        self.updating=False

    def reset(self,x,y):
        super().reset(x,y)
        self.choice_reg.zero_();self.choice_p.fill_(.5);self.choice_sum.zero_()

    def leaf_actions(self,rx,ry,p,seat):
        actor=self.tree.actor;own,opponent=(rx,ry) if actor==0 else (ry,rx)
        leaf=self.choice_leaf
        if leaf.padded and len(own):
            other=own.new_zeros(leaf.shape);other.reshape(-1,len(self.d))[leaf.positions]=opponent
            vc=torch.bmm(other,leaf.exact.transpose(1,2))
            vl=torch.bmm(other,leaf.learned.transpose(1,2))
            q=torch.stack((vc.reshape(-1,len(self.d))[leaf.positions],vl.reshape(-1,len(self.d))[leaf.positions]),1)
            if seat==actor:return (q*p).sum(1),q
            weighted=[own.new_zeros(leaf.shape) for _ in (0,1)]
            for a in (0,1):weighted[a].reshape(-1,len(self.d))[leaf.positions]=own*p[:,a]
            value=-torch.bmm(weighted[0],leaf.exact)-torch.bmm(weighted[1],leaf.learned)
            return value.reshape(-1,len(self.d))[leaf.positions],q
        value=torch.empty_like(own);q=torch.empty_like(p)
        for ids,exact,learned in leaf.groups:
            q[ids,0]=opponent[ids]@exact.T;q[ids,1]=opponent[ids]@learned.T
            if seat==actor:value[ids]=(q[ids]*p[ids]).sum(1)
            else:value[ids]=-(own[ids]*p[ids,0])@exact-(own[ids]*p[ids,1])@learned
        return value,q

    def choice_average(self):
        mass=self.choice_sum.sum(1,keepdim=True)
        return torch.where(mass>0,self.choice_sum/mass.clamp_min(1e-30),.5)

    def update_choice_policy(self):
        # Write the normalized regrets directly into the existing policy.
        # A separate quotient and torch.where result each duplicate this large
        # [batch * frontier, 2, hand] tensor during graph capture.
        mass=self.choice_reg.sum(1,keepdim=True)
        torch.div(self.choice_reg,mass.clamp_min(1e-30),out=self.choice_p)
        self.choice_p.masked_fill_(~(mass>0),.5)

    def leaves(self,reaches,seat):
        if not len(self.tree.boundary):return None
        rx,ry=(r[:,self.tree.boundary].reshape(-1,len(self.d)) for r in reaches)
        if self.updating and seat==0 and not getattr(self,'relative_frontier_average',False):
            own=rx if self.tree.actor==0 else ry
            self.choice_sum.add_((self.counter+1)*own[:,None]*self.choice_p)
        p=self.choice_p if self.updating else self.choice_average()
        value,q=self.leaf_actions(rx,ry,p,seat)
        if self.updating and seat==self.tree.actor:
            delta=q-q[:,:1]
            advantage=delta-(delta*p).sum(1,keepdim=True)
            scale=q.abs().amax(1,keepdim=True)
            advantage=torch.where(advantage.abs()>8*torch.finfo(q.dtype).eps*scale,advantage,0.)
            self.choice_reg.add_(advantage).clamp_min_(0)
            self.update_choice_policy()
        return value.reshape(self.batch,len(self.tree.boundary),len(self.d))

    def step(self,observer=None):
        self.updating=True
        try:return super().step(observer)
        finally:self.updating=False

    @torch.no_grad()
    def inspect(self):
        self.fresh=True;p=self.average();roots=self.entered(average=True)
        reach=self.reaches(p,*roots);values=[];br=[]
        for seat in (0,1):
            leaves=self.leaves(reach,seat) if len(self.tree.boundary) else None
            values.append(self.backup(p,reach,seat,leaves)[0])
            brleaves=leaves
            if len(self.tree.boundary) and seat==self.tree.actor:
                rx,ry=(r[:,self.tree.boundary].reshape(-1,len(self.d)) for r in reach)
                _,q=self.leaf_actions(rx,ry,self.choice_average(),seat)
                brleaves=q.amax(1).reshape(self.batch,len(self.tree.boundary),len(self.d))
            br.append(self.backup(p,reach,seat,brleaves,best_response=True)[0])
        return p,reach,values,br


class ExplicitChoiceSearch(sog.SOGSearch):
    def solve(self,*args,**kwargs):
        original=sog.SOGEngine;sog.SOGEngine=ExplicitChoiceEngine
        try:return super().solve(*args,**kwargs)
        finally:sog.SOGEngine=original


class GreedyAverageChoiceEngine(ExplicitChoiceEngine):
    """Best-respond at the frontier each update, but retain its true average.

    This isolates continuation-policy reconstruction from adding frontier
    regret minimizers. Inspection never best-responds anew to average ranges.
    """
    def leaves(self,reaches,seat):
        if not self.updating:return super().leaves(reaches,seat)
        if not len(self.tree.boundary):return None
        rx,ry=(r[:,self.tree.boundary].reshape(-1,len(self.d)) for r in reaches)
        _,q=self.leaf_actions(rx,ry,self.choice_p,self.tree.actor)
        choice=(q[:,1]>=q[:,0]).long()
        p=torch.nn.functional.one_hot(choice,2).permute(0,2,1).to(q)
        if seat==0:
            own=rx if self.tree.actor==0 else ry
            self.choice_sum.add_((self.counter+1)*own[:,None]*p)
        self.choice_p.copy_(p)
        value=(q*p).sum(1) if seat==self.tree.actor else self.leaf_actions(rx,ry,p,seat)[0]
        return value.reshape(self.batch,len(self.tree.boundary),len(self.d))


class GreedyAverageChoiceSearch(sog.SOGSearch):
    def solve(self,*args,**kwargs):
        original=sog.SOGEngine;sog.SOGEngine=GreedyAverageChoiceEngine
        try:return super().solve(*args,**kwargs)
        finally:sog.SOGEngine=original
