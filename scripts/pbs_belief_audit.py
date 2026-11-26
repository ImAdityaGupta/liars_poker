"""Offline reconstruction utilities; never used as policy inputs."""
import torch


@torch.no_grad()
def factor_scoring_joint(deal,joint,steps=4000,tolerance=1e-10):
    """Recover likelihood factors only if J is compatible with D*x*y.

    Fixed private policy draws and observed public actions yield this form in
    the scorer. A general mixture over hidden draws need not factor; check the
    whole joint, not just its marginals, and reject such cases.
    """
    d=deal.double();j=joint.double()/joint.sum()
    mx,my=j.sum(1),j.sum(0);x=torch.ones_like(mx);y=torch.ones_like(my)
    for i in range(steps):
        x=mx/(d@y).clamp_min(1e-300);x/=x.sum()
        y=my/(x@d).clamp_min(1e-300);y/=y.sum()
        if i%25==0 or i==steps-1:
            reconstructed=x[:,None]*d*y[None];reconstructed/=reconstructed.sum()
            error=float((reconstructed-j).abs().sum())
            if error<tolerance:return x[None],y[None],error
    raise ValueError(f'Scoring joint did not factor: L1 error {error}')
