"""Bounded, grouped contractions for publicly conditioned per-hand experts."""
import torch
from scripts.pbs_large_choice import LargeChoiceEngine


class ContextEngine(LargeChoiceEngine):
    def __init__(self,*args,net,**kwargs):
        super().__init__(*args,net=net,**kwargs)
        self.context_model=net;h=len(self.d);k=net.k
        self.gates=self.d.new_full((self.batch*len(self.tree.boundary),1 if net.kind=='global4' else h,k),1/k)
        self.context_groups=[]
        for ids,call,_ in self.choice_leaf.groups:
            claim=int(self.tree.lasts[self.tree.boundary[ids[0]%len(self.tree.boundary)]])
            experts=list(net.weighted_experts[claim].unbind(0))
            self.context_groups.append((claim,torch.cat([call.T]+[m.T for m in experts],1).contiguous(),
                torch.cat([call]+experts,0).contiguous()))

    def leaves(self,reaches,seat,*,initial_values=None,best_response=False):
        if not len(self.tree.boundary):return None
        count,h,actor=len(self.tree.boundary),len(self.d),self.tree.actor
        value=self.d.new_empty(self.batch*count,h) if initial_values is None else initial_values
        probability=None if best_response or self.updating else self.choice_average()
        for (ids,_,_),(claim,forward,backward) in zip(self.choice_leaf.groups,self.context_groups):
            for begin in range(0,len(ids),self.leaf_rows):
                ii=ids[begin:begin+self.leaf_rows];nodes=self.tree.boundary[ii%count];batch=ii//count
                own,other=reaches[actor][batch,nodes],reaches[1-actor][batch,nodes]
                if not self.updating or seat==0:
                    g=self.context_model.gate(claim,own,other)
                    if self.updating:self.gates[ii]=g[:,:1] if self.context_model.kind=='global4' else g
                else:g=self.gates[ii]
                if best_response:p=None
                elif probability is not None:p=probability[ii]
                else:
                    reg=self.choice_reg[ii];mass=reg.sum(1,keepdim=True)
                    p=torch.where(mass>0,reg/mass.clamp_min(1e-30),.5)
                if self.updating and seat==0:self.choice_sum[ii]+=((self.counter+1)*own[:,None]*p)
                if seat==actor:
                    q=self.mm(other,forward).reshape(-1,self.context_model.k+1,h)
                    qc=q[:,0];qm=(q[:,1:]*g.transpose(1,2)).sum(1)
                    out=torch.maximum(qc,qm) if best_response else qc*p[:,0]+qm*p[:,1]
                    if self.updating:
                        delta=qm-qc;mean=delta*p[:,1]
                        advantage=torch.stack((-mean,delta-mean),1)
                        scale=torch.maximum(qc.abs(),qm.abs())[:,None]
                        advantage=torch.where(advantage.abs()>8*torch.finfo(value.dtype).eps*scale,advantage,0.)
                        self.choice_reg[ii]=(self.choice_reg[ii]+advantage).clamp_min(0)
                else:
                    weights=(own*p[:,1])[:,:,None]*g
                    packed=torch.cat((own*p[:,0],weights.transpose(1,2).flatten(1)),1)
                    out=-self.mm(packed,backward)
                if initial_values is None:value[ii]=out
                else:value[batch,nodes]=out
        return value.reshape(self.batch,count,h) if initial_values is None else None

    @torch.no_grad()
    def inspect(self):
        p=self.average();roots=self.entered(average=True);reach=self.reaches(p,*roots)
        values=[];br=[]
        for s in (0,1):
            leaf=self.leaves(reach,s) if len(self.tree.boundary) else None
            values.append(self.backup(p,reach,s,leaf)[0])
            brleaf=self.leaves(reach,s,best_response=True) if len(self.tree.boundary) and s==self.tree.actor else leaf
            br.append(self.backup(p,reach,s,brleaf,best_response=True)[0])
        return p,reach,values,br


class ContextSearch:
    def __new__(cls,*args,**kwargs):
        from scripts import pbs_large_search as module
        class Search(module.LargeChoiceSearch):
            def solve(self,*args,**kwargs):
                original=module.LargeChoiceEngine;module.LargeChoiceEngine=ContextEngine
                try:return super().solve(*args,**kwargs)
                finally:module.LargeChoiceEngine=original
        return Search(*args,**kwargs)
