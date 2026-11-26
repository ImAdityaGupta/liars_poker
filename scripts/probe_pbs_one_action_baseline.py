"""Finite saved-PBS screen: one legal own-hand action, then forced CALL.

No production model changes. Reports raw offsets, not fitted residual strength.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, fcntl, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model
from scripts.pbs55_weighted_learning import hand_weights
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs_ply4_study_analysis import public_fold
from scripts.run_pbs30 import atomic_json


def one_action(d, call, last, x, y, mode):
    """P1 acts; P2 CALLs every raise. P1 never observes P2's hand."""
    u = torch.cat((call[last:last+1], -call[last+1:]), 0)
    m0, m1 = y @ d.T, x @ d
    av = torch.einsum('bj,aij->bai', y, u) / m0[:, None].clamp_min(1e-30)
    if mode == 'uniform':
        p = torch.full_like(av, 1/len(u))
    else:
        score = av if mode == 'posterior_best' else (u.sum(2)/d.sum(1)[None].clamp_min(1e-30))[None].expand_as(av)
        choice = score.argmax(1)
        p = torch.zeros_like(av).scatter_(1, choice[:, None], 1)
    v0 = (p*av).sum(1)
    v1 = -torch.einsum('bi,bai,aij->bj', x, p, u) / m1.clamp_min(1e-30)
    return v0, v1


@torch.no_grad()
def main(a):
    lock = Path('artifacts/pbs_dual_gpu.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX)
    torch.set_num_threads(1); torch.set_float32_matmul_precision('highest')
    out = Path(a.out)
    q = torch.load(out/'strong_early/targets.pt', map_location='cpu', weights_only=False)['queries']
    assert bool((q['actor']==0).all()), 'This screen is deliberately P1-to-act only.'
    d,t,c = game55('cuda')
    state = torch.load('artifacts/pbs_strong_B_20261112/checkpoint.pt', map_location='cpu', weights_only=False, mmap=True)
    net = make_model(d,t,c,state['model_config'],state['model']).eval()
    x,y = valid_range(q['x'].cuda()),valid_range(q['y'].cuda()); last=q['last'].cuda()
    target = tuple(q[f'v{s}'].cuda() for s in (0,1))
    predictions = {'current_call':net.call_values(last,x,y,0), 'network_B12':net(last,x,y,0)}
    groups=[(int(z),torch.where(last==z)[0]) for z in last.unique().tolist()]
    times={}
    for mode in ('uniform','prior_best','posterior_best'):
        def evaluate():
            v = (torch.empty_like(x),torch.empty_like(y))
            for z,ids in groups:
                vv=one_action(d,net.call_payoff,z,x[ids],y[ids],mode)
                for s in (0,1):v[s][ids]=vv[s]
            return v
        evaluate(); torch.cuda.synchronize(); start=time.perf_counter()
        for _ in range(5):v=evaluate()
        torch.cuda.synchronize(); times[mode]=(time.perf_counter()-start)/5
        predictions[mode]=v
        m0,m1=x*(y@d.T),y*(x@d)
        coherence=float((((v[0]*m0).sum(1)+(v[1]*m1).sum(1)).abs()/m0.sum(1).clamp_min(1e-30)).max())
        assert coherence<2e-5, (mode,coherence)
        assert max(float(v[s].abs().max()) for s in (0,1))<1.00001
    # Independent explicit joint-matrix check for one PBS, all three policies.
    z=int(last[0]);u=torch.cat((net.call_payoff[z:z+1],-net.call_payoff[z+1:]),0)
    for mode in times:
        scores=torch.einsum('aij,j->ai',u,y[0])/(y[0]@d.T)[None].clamp_min(1e-30)
        if mode=='prior_best':scores=u.sum(2)/d.sum(1)[None].clamp_min(1e-30)
        p=torch.full_like(scores,1/len(u)) if mode=='uniform' else torch.zeros_like(scores).scatter_(0,scores.argmax(0)[None],1)
        joint=(u*p[:,:,None]).sum(0)
        expected=(joint@y[0]/(y[0]@d.T).clamp_min(1e-30), -(x[0]@joint)/(x[0]@d).clamp_min(1e-30))
        assert max(float((predictions[mode][s][0]-expected[s]).abs().max()) for s in (0,1))<2e-5
    fold=public_fold(q['history_lo'],q['history_hi']).cuda()
    test=fold==1;cal=fold==0
    weights=hand_weights(d,x,y,.1)
    blend={}
    for mode in times:
        # One shared coefficient for both heads retains a legal mixture.
        delta=[predictions[mode][s]-predictions['current_call'][s] for s in (0,1)]
        residual=[target[s]-predictions['current_call'][s] for s in (0,1)]
        numerator=sum((delta[s]*residual[s]*weights[s])[cal].sum() for s in (0,1))
        denominator=sum((delta[s].square()*weights[s])[cal].sum() for s in (0,1))
        beta=float((numerator/denominator.clamp_min(1e-30)).clamp(0,1))
        blend[mode]=beta
        predictions['call_blend_'+mode]=tuple(predictions['current_call'][s]+beta*delta[s] for s in (0,1))
    report={}
    for floor in (0.,.1):
        w=hand_weights(d,x,y,floor)
        report[str(floor)]={name:[float(((v[s]-target[s]).square()*w[s]).sum(1)[test].mean().sqrt()) for s in (0,1)] for name,v in predictions.items()}
    result=dict(rows=len(x),test_rows=int(test.sum()),calibration_rows=int(cal.sum()),test_seat_rmse=report,
        batched_seconds=times,blend_coefficients=blend,correctness='Own-hand legal policies; joint-matrix parity, bounds and zero-sum checked.',
        caveat='Raw baseline errors against frozen approximate teachers. This does not test a learned residual or whole-game policy. Best responses here are only to forced CALL.')
    atomic_json(out/'one_action_baseline.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);main(p.parse_args())
