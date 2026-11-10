"""Zero-mean action controls for fixed-opponent range evaluation.

Baselines can be inaccurate: subtracting the sampled baseline and adding its
exact action expectation preserves the expected score. Fit coefficients on
separate pilot trajectories, then hold them fixed for reported confirmation.
"""
import math
import numpy as np
import torch
from scripts.pbs18_value_v2 import valid_range


@torch.no_grad()
def action_baselines(search,joint,actual,probabilities,columns,legal,last,ax,ay,actor,defender):
    n,a,h=actual.shape;device=actual.device
    q=actual.new_zeros((n,a));call=actual.new_zeros((n,a))
    ids=(last>=0).nonzero().flatten()
    if len(ids):
        holds=search.t[:,:,last[ids]].permute(2,0,1).double()
        win=(holds if actor!=defender else 1-holds) if not torch.is_tensor(defender) else torch.where((defender[ids]!=actor)[:,None,None],holds,1-holds)
        likelihood=actual[ids,0].double()
        weighted=joint[ids]*(likelihood[:,:,None] if actor==0 else likelihood[:,None,:])
        v=(weighted*win).sum((1,2))/probabilities[ids,0].clamp_min(1e-30)
        q[ids,0]=v.float();call[ids,0]=v.float()-.5
    row,col=(legal&(columns>0)&(probabilities>0)).nonzero(as_tuple=True)
    # Bounded extra inference; much less work than hundreds of CFR updates.
    for r,c in zip(row.split(2048),col.split(2048)):
        x,y=ax[r],ay[r];likelihood=actual[r,c]
        if actor==0:x=valid_range(x*likelihood)
        else:y=valid_range(y*likelihood)
        values=search.net(columns[r,c]-1,x,y,1-actor)
        if torch.is_tensor(defender):
            v=torch.where((defender[r]==0)[:,None],values[0],values[1])
            mass=torch.where((defender[r]==0)[:,None],x*(y@search.d.T),y*(x@search.d))
        else:
            v=values[defender]
            mass=x*(y@search.d.T) if defender==0 else y*(x@search.d)
        mass=mass/mass.sum(1,keepdim=True).clamp_min(1e-30)
        q[r,c]=((v*mass).sum(1)*.5+.5).clamp(0,1)
    return torch.stack((q,call),2).double()


def action_correction(probabilities,baselines,chosen):
    p=probabilities/probabilities.sum(1,keepdim=True)
    return (p[:,:,None]*baselines).sum(1)-baselines[torch.arange(len(p),device=p.device),chosen]


def fit_coefficients(scores,controls):
    y=np.asarray(scores,dtype=np.float64);z=np.asarray(controls,dtype=np.float64)
    zc=z-z.mean(0);yc=y-y.mean()
    cov=zc.T@zc/max(1,len(y)-1)
    ridge=max(float(np.trace(cov))*1e-6,1e-10)
    return np.linalg.solve(cov+np.eye(z.shape[1])*ridge,-zc.T@yc/max(1,len(y)-1)).tolist()


def summarize_controlled(scores,controls,coefficients):
    y=np.asarray(scores,dtype=np.float64);z=np.asarray(controls,dtype=np.float64)
    corrected=y+z@np.asarray(coefficients)
    n=len(y);mean=float(corrected.mean());var=float(corrected.var(ddof=1)) if n>1 else None
    se=math.sqrt(var/n) if var is not None else None
    return dict(games=n,trajectories=n,win_percent=100*mean,
        ci95=None if se is None else [max(0,100*(mean-1.96*se)),min(100,100*(mean+1.96*se))],
        variance=var,standard_error=se,raw_win_percent=100*float(y.mean()),
        raw_variance=float(y.var(ddof=1)) if n>1 else None,
        control_means=z.mean(0).tolist(),control_coefficients=list(coefficients),
        ci_method='independent trajectories; coefficients frozen using separate pilot')
