"""Read-only PBS envelope/concavity checks; no policy-strength claim.

For an exact zero-sum continuation value, conditional hand values specify
supergradients in a player's own unnormalised reach factors. Aggregate
zero-sum projection alone need not make a learned pair of heads coherent.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model
from scripts.pbs55_weighted_learning import hand_weights
from scripts.pbs_plateau_diagnostics import write_json, region


def main(a):
    out = Path(a.out)
    lock = Path('artifacts/pbs_dual_gpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1); torch.set_float32_matmul_precision('highest')
    torch.manual_seed(8111481)
    started = time.perf_counter()
    package = torch.load(out/'panel.pt', map_location='cpu', weights_only=False)
    data = package['data']; d,t,c = game55('cuda')
    net = make_model(d,t,c,package['model_config'],package['model']).eval().double()
    d = d.double()
    last, actor = data['last'].cuda(), data['actor'].cuda()
    x0,y0 = data['x'].cuda().double(), data['y'].cuda().double()
    # Input derivatives can overflow float32 on sparse ranges even though the
    # production forward pass is finite. Use float64 and positive-support
    # posterior weights; gradients at absent own types are not unique.
    weights = torch.stack(hand_weights(d,x0,y0,floor=0),1)
    joint_mass = (x0*(y0@d.T)).sum(1)
    records = {}
    for kind in ('exact_call', 'network'):
        x,y = x0.clone().requires_grad_(),y0.clone().requires_grad_()
        values = net.call_values(last,x,y,actor) if kind=='exact_call' else net.nonterminal(last,x,y,actor)
        masses = (y@d.T,x@d)
        scalar = (x*values[0]*masses[0]).sum(1)
        gx,gy = torch.autograd.grad(scalar.sum(), (x,y))
        conditional_gradients = (gx/masses[0].clamp_min(1e-25), -gy/masses[1].clamp_min(1e-25))
        mismatch = torch.stack([(torch.where(masses[s]>1e-25, conditional_gradients[s]-values[s], 0).square()*weights[:,s]).sum(1)
                                for s in (0,1)],1)
        assert bool(torch.isfinite(mismatch).all()), 'Input derivative diagnostic must remain finite'
        zero_sum = ((x*values[0]*masses[0]).sum(1)+(y*values[1]*masses[1]).sum(1))/joint_mass
        rec = dict(envelope_seat_mse=mismatch.detach().cpu().tolist(),
                   maximum_zero_sum_error=float(zero_sum.detach().abs().max()), perturbations={})
        with torch.no_grad():
            swap = net.call_values(last,y0,x0,1-actor) if kind=='exact_call' else net.nonterminal(last,y0,x0,1-actor)
            rec['swap_seat_mse'] = torch.stack([((values[s].detach()-swap[1-s]).square()*weights[:,s]).sum(1)
                                               for s in (0,1)],1).cpu().tolist()
        if kind=='exact_call':
            assert float(mismatch.detach().max()) < 1e-9, mismatch.max()
        with torch.no_grad():
            base = scalar.detach(); cf = (values[0].detach()*masses[0].detach(), values[1].detach()*masses[1].detach())
            direction = torch.rand((2,len(x0),len(d)),device=d.device)*2-1
            for epsilon in (.001,.01,.1):
                tests = []
                for seat in (0,1):
                    px,py=x0.clone(),y0.clone()
                    changed=(px if seat==0 else py)*(1+epsilon*direction[seat])
                    changed/=changed.sum(1,keepdim=True)
                    if seat==0:px=changed
                    else:py=changed
                    pv=net.call_values(last,px,py,actor) if kind=='exact_call' else net.nonterminal(last,px,py,actor)
                    new_scalar=(px*pv[0]*(py@d.T)).sum(1)
                    delta=(px-x0) if seat==0 else (py-y0)
                    linear=base+(cf[0]*delta).sum(1) if seat==0 else base-(cf[1]*delta).sum(1)
                    # P1 value is concave in P1 factors and convex in P2 factors.
                    violation=(new_scalar-linear) if seat==0 else (linear-new_scalar)
                    tests.append(dict(signed_violation=(violation/joint_mass).cpu().tolist(),
                                      scaled_absolute_error=(violation.abs()/joint_mass/epsilon).cpu().tolist()))
                rec['perturbations'][str(epsilon)]=tests
        records[kind]=rec
    result=dict(round=package['round'], rows=len(last),
                last=data['last'].tolist(), actor=data['actor'].tolist(), source=data['source'].tolist(),
                regions=[region(v) for v in data['last'].tolist()], records=records,
                seconds=time.perf_counter()-started,
                caveat='Necessary local consistency checks for exact differentiable equilibrium values; violations are not exploitability estimates. Targets are approximate.')
    write_json(out/'coherence.json',result)
    print(json.dumps(dict(round=package['round'],rows=len(last),seconds=result['seconds'],
          exact_call_control_passed=True, network_seat_rmse=torch.tensor(records['network']['envelope_seat_mse']).mean(0).sqrt().tolist())),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);main(p.parse_args())
