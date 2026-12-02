"""Capacity and hard-choice gradient probes; all rows are fitted, not held out."""
import time
import torch
from scripts.run_pbs_context_research import OUT,setup,atomic,event,clean
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_m_refit import MatrixData
from scripts.pbs_context_m import choice_gradient_prediction

def run():
    d,t,c,original=setup();rows=torch.load(OUT/'range_rows.pt',map_location='cpu',weights_only=False)
    ds=MatrixData(d,rows);h=len(d);base=(original.call_utility+original.correction).clamp(-1,1);result={}
    for separate in (False,True):
        for temp in (0.,.05):
            net=ChoiceMatrixValue(d,t)
            if separate:
                net.call_utility=net.call_utility[ds.last].clone()
                net.correction=torch.nn.Parameter(base[ds.last]-net.call_utility)
                last=torch.arange(len(rows),device=d.device)
            else:
                net.correction.data.copy_(original.correction);last=ds.last
            opt=torch.optim.Adam(net.parameters(),lr=.01);start=time.perf_counter();curve=[]
            name=('per_pbs' if separate else 'shared_claim')+('_smooth_gradient' if temp else '_hard_gradient')
            for step in range(1501):
                pred,qc,qm=choice_gradient_prediction(net,last,ds.x,ds.y,ds.actor,temp)
                if step%250==0:
                    heads=((pred-ds.target).square()*ds.posterior).view(-1,2,h).sum(-1)*2
                    row=dict(step=step,posterior_rmse=float(heads.mean().sqrt()),
                        actor_rmse=float(heads.gather(1,ds.actor[:,None]).mean().sqrt()),
                        other_rmse=float(heads.gather(1,1-ds.actor[:,None]).mean().sqrt()),seconds=time.perf_counter()-start)
                    curve.append(row);event(stage='dense_capacity',arm=name,**row)
                if step==1500:break
                loss=((pred-ds.target).square()*ds.weights).sum(1).mean()
                target=torch.where(ds.actor[:,None]==0,ds.target[:,:h],ds.target[:,h:])
                weights=torch.where(ds.actor[:,None]==0,ds.weights[:,:h],ds.weights[:,h:])
                loss+=.5*(((target-qm).clamp_min(0).square())*weights*(target>qc+.02)).sum(1).mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                with torch.no_grad():net.correction.copy_((net.call_utility+net.correction).clamp(-1,1)-net.call_utility)
            result[name]=curve;atomic(OUT/'dense_capacity.json',dict(curves=result,rows=len(rows),
                interpretation='Oracle fits to all target labels, no held-out or playable-policy claim.'))
            del net,opt;clean()

if __name__=='__main__':run()
