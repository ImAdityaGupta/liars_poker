"""Oracle capacity only: independently fit each PBS; never a playable model."""
import time
import torch
from scripts.run_pbs_context_research import OUT,setup,atomic,event
from scripts.pbs_m_refit import MatrixData
from scripts.pbs_potential_m import PotentialM


class OraclePotential(PotentialM):
    def __init__(self,d,t,c,base,last):
        super().__init__(d,t,c,base)
        self.base=self.base[last].clone();self.call_utility=self.call_utility[last].clone()
        for p in self.parameters():p.requires_grad_(False)
        initial=d.new_zeros(len(last),len(d),4);initial[:,:,(0,2)]=-2
        self.raw=torch.nn.Parameter(initial)
    def coefficients(self,last,own,other):
        p=self.raw[last];lam=.5*p[:,:,0].sigmoid();mu=.5*p[:,:,2].sigmoid()
        return lam,lam*p[:,:,1].tanh(),mu,mu*p[:,:,3].tanh()


def run():
    d,t,c,original=setup();rows=torch.load(OUT/'range_rows.pt',map_location='cpu',weights_only=False)
    ds=MatrixData(d,rows);base=(original.call_utility+original.correction).clamp(-1,1)
    net=OraclePotential(d,t,c,base,ds.last);ids=torch.arange(len(rows),device=d.device)
    opt=torch.optim.Adam([net.raw],lr=.02);curves=[];start=time.perf_counter();h=len(d)
    for step in range(2001):
        pred,qc,qm=net.predict(ids,ds.x,ds.y,ds.actor,details=True)
        if step%500==0:
            posterior=float(((pred-ds.target).square()*ds.posterior).sum(1).mean().sqrt())
            fit=float(((pred-ds.target).square()*ds.weights).sum(1).mean().sqrt())
            row=dict(step=step,posterior_rmse=posterior,fit_rmse=fit,seconds=time.perf_counter()-start)
            curves.append(row);event(stage='oracle_capacity',**row)
        if step==2000:break
        loss=(torch.nn.functional.smooth_l1_loss(pred,ds.target,reduction='none')*ds.weights).sum(1).mean()
        target=torch.where(ds.actor[:,None]==0,ds.target[:,:h],ds.target[:,h:])
        weights=torch.where(ds.actor[:,None]==0,ds.weights[:,:h],ds.weights[:,h:])
        loss+=.5*(((target-qm).clamp_min(0).square())*weights*(target>qc+.02)).sum(1).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    atomic(OUT/'capacity_oracle.json',dict(curves=curves,rows=len(rows),
        interpretation='Each PBS gets separate parameters fitted to its own targets. Capacity bound only, no generalization or playable-policy claim.'))


if __name__=='__main__':run()
