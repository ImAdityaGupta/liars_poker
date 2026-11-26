"""Current-belief HALF0 leaf optimizations; no stale belief predictions."""
import torch
from scripts.pbs_rectangular_search import RectHalfLeaf


class FastRectHalfLeaf(RectHalfLeaf):
    def __init__(self,*args,flat_q=False,reuse_choice=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.flat_q=flat_q;self.reuse_choice=reuse_choice and self.actor==0 and not self.packed
        self.choices=[];self.zero_choices=[]
        if self.reuse_choice:
            for ids,u,flat in self.parts:
                uniform=u.new_ones(len(ids),u.shape[-1])/u.shape[-1]
                q=(uniform[None]@u.transpose(1,2)).transpose(0,1)
                self.zero_choices.append(q.argmax(1))
                self.choices.append(torch.empty_like(self.zero_choices[-1]))

    def value(self,rx,ry,seat):
        if self.packed:return super().value(rx,ry,seat)
        own,opp=(rx,ry) if self.actor==0 else (ry,rx)
        out=(rx if seat==0 else ry).new_zeros(len(rx),(rx if seat==0 else ry).shape[-1])
        for i,(ids,u,flat) in enumerate(self.parts):
            factors=opp[ids]
            if self.reuse_choice and seat!=self.actor:
                choice=torch.where(factors.sum(-1,keepdim=True)>0,self.choices[i],self.zero_choices[i])
            else:
                if seat!=self.actor:factors=torch.where(factors.sum(-1,keepdim=True)>0,factors,torch.ones_like(factors)/factors.shape[-1])
                q=((factors@flat.T).reshape(len(ids),len(u),u.shape[1]) if self.flat_q
                   else (factors[None]@u.transpose(1,2)).transpose(0,1))
                choice=q.argmax(1)
                if self.reuse_choice:self.choices[i].copy_(choice)
            if seat==self.actor:
                out[ids]=.5*(q[:,0]+q.gather(1,choice[:,None]).squeeze(1))
            else:
                weights=own.new_zeros(len(ids),len(u),u.shape[1]).scatter_(1,choice[:,None],own[ids][:,None])
                out[ids]=-.5*(own[ids]@u[0]+weights.flatten(1)@flat)
        return out
