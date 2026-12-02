"""Cheap unbiased action controls from the frozen CALL/continuation surrogate.

This changes scoring only. It never supplies probabilities to either player.
At a forced raise the next actor chooses CALL/A/B against uniform X/Y;
the exact posterior over both hands is integrated, with no sampled rollouts.
"""
import torch

class MatrixActionControl:
    names=['frozen_matrix_action_control_v1']
    def __init__(self,truth,experts,chunk=64):
        self.truth=truth;self.device=truth.device;self.chunk=chunk
        self.modes=experts.mean(2).double();self.call=(1-2*truth.permute(2,0,1)).double()

    @torch.no_grad()
    def baselines(self,histories,joint,actual,probabilities,columns,legal,last,actor,defender):
        result=torch.full((*probabilities.shape,1),.5,device=self.device,dtype=torch.float64)
        has=(last>=0).nonzero().flatten()
        if len(has):
            c=self.call[last[has]]
            weighted=joint[has]*(actual[has,0,:,None] if actor==0 else actual[has,0,None,:]).double()
            utility=(weighted*c).sum((1,2))/probabilities[has,0].clamp_min(1e-300)
            result[has,0,0]=(1+torch.where(defender[has]==actor,utility,-utility))/2
        rr,cc=(legal&(columns>0)&(probabilities>0)).nonzero(as_tuple=True)
        for rows,cols in zip(rr.split(self.chunk),cc.split(self.chunk)):
            claim=columns[rows,cols]-1;like=actual[rows,cols].double()
            w=joint[rows]*(like[:,:,None] if actor==0 else like[:,None,:])
            # Orient [next actor hand, other hand], matching the matrix convention.
            if actor==0:w=w.transpose(1,2)
            qcall=(w*self.call[claim]).sum(2)
            qa=(w*self.modes[claim,0]).sum(2);qb=(w*self.modes[claim,1]).sum(2)
            value=torch.stack((qcall,qa,qb),1).max(1).values.sum(1)/probabilities[rows,cols].clamp_min(1e-300)
            utility=torch.where(defender[rows]==1-actor,value,-value)
            result[rows,cols,0]=(1+utility)/2
        assert bool(torch.isfinite(result).all())
        return result
