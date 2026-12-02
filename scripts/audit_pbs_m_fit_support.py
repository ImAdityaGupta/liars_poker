"""Measure the continuation fitting blind spot created by a hard CALL maximum.

Read-only diagnostic: no changed targets, payoffs, optimizer or policies.
"""
import torch
from scripts.pbs_m_refit import MatrixData
from scripts.run_pbs_m_structure import LAB,OUT,SOURCE,setup,atomic
from scripts.pbs_m_structure import load_model


@torch.no_grad()
def run():
    d,t,c,_=setup();result={}
    datasets={name:MatrixData(d,torch.load(LAB/'matrix_refit_20261125'/file,
        map_location='cpu',weights_only=False)) for name,file in
        [('expanded','teacher_rows.pt'),('frontier','frontier_rows.pt')]}
    for kind in ('original','dense','rank16','rank64','features','ranges'):
        net=load_model(SOURCE if kind=='original' else OUT/f'{kind}.pt',d,t,c);panels={}
        for name,ds in datasets.items():
            parts=[]
            for ix in ds.valid.split(128):
                actor,last=ds.actor[ix],ds.last[ix]
                own=torch.where(actor[:,None]==0,ds.x[ix],ds.y[ix])
                other=torch.where(actor[:,None]==0,ds.y[ix],ds.x[ix])
                target=torch.where(actor[:,None]==0,ds.target[ix,:len(d)],ds.target[ix,len(d):])
                call=net.call_utility[last]
                if kind=='ranges':
                    expert=net.matrices()[last];gate=net.gate(last,own,other)[:,None,None]
                    m=expert[:,1]+gate*(expert[:,0]-expert[:,1])
                else:m=(net.call_utility+net.correction).clamp(-1,1)[last]
                mass=other@d.T
                qc=torch.bmm(call*d,other[:,:,None]).squeeze(-1)/mass.clamp_min(1e-30)
                qm=torch.bmm(m*d,other[:,:,None]).squeeze(-1)/mass.clamp_min(1e-30)
                weights=own*mass;weights/=weights.sum(1,keepdim=True)
                positive=(target-qc>.05)
                inactive=(qm<=qc)
                hidden=positive&inactive
                parts.append(torch.stack(((weights*positive).sum(1),(weights*hidden).sum(1),
                    (weights*hidden*(target-qc)).sum(1),
                    (weights*(target<qc-.05)).sum(1)),1))
            values=torch.cat(parts).mean(0).cpu().tolist()
            panels[name]=dict(rows=len(ds.valid),target_above_call_mass=values[0],
                positive_target_but_zero_actor_gradient_mass=values[1],
                missed_advantage_on_inactive_continuation=values[2],target_below_call_mass=values[3],
                threshold_utility=.05)
        result[kind]=panels
    atomic(OUT/'fit_support_audit.json',result);return result


if __name__=='__main__':
    import json
    print(json.dumps(run()))
