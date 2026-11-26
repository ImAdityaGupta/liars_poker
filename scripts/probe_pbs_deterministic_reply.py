"""Saved-PBS audit of deterministic baselines and their missing reply value."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse,fcntl,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55,SPEC
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_half_call_baseline import best_action_then_call
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs55_weighted_learning import hand_weights
from scripts.pbs_ply4_study_analysis import public_fold
from scripts.pbs_protected_supervision import histories
from liars_poker.env import rules_for_spec
from scripts.run_pbs30 import atomic_json


def reply_backup(d,call,last,x,y):
    """P1 fixed half-mixture action rule; P2 best reply then P1 forced CALL.

    For a zero-reach action the P2 response uses P1's parent range. This is an
    explicit off-path completion, not a claim about uniquely implied beliefs.
    """
    u=torch.cat((call[last:last+1],-call[last+1:]),0)
    mass0,mass1=y@d.T,x@d
    av=torch.einsum('bj,aij->bai',y,u)/mass0[:,None].clamp_min(1e-30)
    choice=av.argmax(1)
    pi=.5*torch.zeros_like(av).scatter_(1,choice[:,None],1);pi[:,0]+=.5
    v0=pi[:,0]*av[:,0]
    v1=-((x*pi[:,0])@call[last])/mass1.clamp_min(1e-30)
    child0=torch.empty_like(av);child0[:,0]=av[:,0]
    for a in range(1,len(u)):
        ids=torch.where(pi[:,a].sum(1)>0)[0]
        if not len(ids):continue
        branch=x[ids]*pi[ids,a]
        belief=valid_range(torch.where(branch.sum(1,keepdim=True)>0,branch,x[ids]))
        r0,r1=best_action_then_call(d,call,last+a,belief,y[ids],1)
        v0[ids]+=pi[ids,a]*r0
        v1[ids]+=(branch@d)/mass1[ids].clamp_min(1e-30)*r1
        child0[ids,a]=r0
    return (v0,v1),pi,choice


def verify_tiny():
    """Independent scalar traversal, both hand-conditioned expectations."""
    torch.manual_seed(93)
    d=torch.rand(3,3,dtype=torch.float64);d[0,2]=0;d/=d.sum()
    call=(1-2*(torch.rand(4,3,3)>.5).double())*d
    x=valid_range(torch.rand(1,3,dtype=d.dtype));y=valid_range(torch.rand(1,3,dtype=d.dtype))
    for last in (0,2,3):
        (v0,v1),pi,_=reply_backup(d,call,last,x,y)
        payoff=torch.zeros_like(d)
        for i in range(3):
            for j in range(3):
                if d[i,j]==0:continue
                val=float(pi[0,0,i]*call[last,i,j]/d[i,j])
                for a in range(1,4-last):
                    claim=last+a
                    belief=x[0]*pi[0,a]
                    if belief.sum()==0:belief=x[0]
                    candidates=[claim]+list(range(claim+1,4))
                    # P2 CALL payoff is negative P1 call_payoff[claim].
                    values=[float((belief*call[claim,:,j]).sum())]
                    values.extend(float(-(belief*call[b,:,j]).sum()) for b in candidates[1:])
                    selected=max(range(len(values)),key=lambda k:values[k])
                    u=-call[claim,i,j]/d[i,j] if selected==0 else call[candidates[selected],i,j]/d[i,j]
                    val+=float(pi[0,a,i]*u)
                payoff[i,j]=val
        expected0=(payoff*d*y[0]).sum(1)/(y@d.T)[0]
        expected1=-(payoff*d*x[0,:,None]).sum(0)/(x@d)[0]
        torch.testing.assert_close(v0[0],expected0,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(v1[0],expected1,atol=1e-12,rtol=1e-12)


@torch.no_grad()
def main(a):
    verify_tiny()
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    q=torch.load('artifacts/pbs_ply4_study_20261114/strong_early/targets.pt',map_location='cpu',weights_only=False)['queries']
    assert bool((q['actor']==0).all())
    d,t,c=game55('cuda');net=SeatValue(d,t,c).eval()
    x,y=valid_range(q['x'].cuda()),valid_range(q['y'].cuda());last=q['last'].cuda()
    target=(q['v0'].cuda(),q['v1'].cuda());weights=hand_weights(d,x,y,.1)
    marginal=(x*(y@d.T),y*(x@d));marginal=tuple(v/v.sum(1,keepdim=True) for v in marginal)
    call=net.call_values(last,x,y,0)
    one=(torch.empty_like(x),torch.empty_like(y));reply=(torch.empty_like(x),torch.empty_like(y))
    choices=torch.empty_like(x,dtype=torch.long)
    torch.cuda.synchronize();start=time.perf_counter()
    for z in last.unique().tolist():
        ids=torch.where(last==z)[0]
        for ix in ids.split(64):
            ov=best_action_then_call(d,net.call_payoff,z,x[ix],y[ix],0)
            rv,pi,choice=reply_backup(d,net.call_payoff,z,x[ix],y[ix])
            for s in (0,1):one[s][ix]=ov[s];reply[s][ix]=rv[s]
            choices[ix]=choice
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    half=tuple(.5*(call[s]+one[s]) for s in (0,1))
    softened=tuple(.5*(half[s]+reply[s]) for s in (0,1))
    predictions=dict(call=call,half=half,reply=reply,soft_reply=softened)
    for name,v in predictions.items():
        assert max(float(z.abs().max()) for z in v)<1.0001
        coherence=((v[0]*marginal[0]).sum(1)+(v[1]*marginal[1]).sum(1)).abs().max()
        assert coherence<2e-5,(name,float(coherence))
    assert float((half[1]-reply[1]).clamp_min(0).max())<2e-5
    folds=public_fold(q['history_lo'],q['history_hi']).cuda();test=folds==1
    rules=rules_for_spec(SPEC)
    def label(z):
        return f'{rules.claims[z][0]} '+','.join(f'{r}x{n}' for r,n in rules.claim_requirements(z))
    categories=[rules.claims[int(z)][0] for z in q['last']]
    groups={'test_all':test,'all':torch.ones(len(x),dtype=torch.bool,device='cuda')}
    for z in range(4):groups[f'test_zone{z}']=test&(q['zone'].cuda()==z)
    for kind in sorted(set(categories)):groups['test_'+kind]=test&torch.tensor([v==kind for v in categories],device='cuda')
    metrics={}
    error={name:torch.stack([((v[s]-target[s]).square()*weights[s]).sum(1) for s in (0,1)],1) for name,v in predictions.items()}
    for group,mask in groups.items():
        if not bool(mask.any()):continue
        metrics[group]=dict(rows=int(mask.sum()),predictions={name:dict(seat_rmse=e[mask].mean(0).sqrt().tolist(),both_rmse=float(e[mask].mean().sqrt()),
            seat_bias=[float(((predictions[name][s]-target[s])*weights[s]).sum(1)[mask].mean()) for s in (0,1)]) for name,e in error.items()})
    # Concrete high-error, materially probable hands, not just tiny-mass extremes.
    history=histories(q);examples=[]
    for row in torch.where(test)[0][torch.argsort(error['half'][test,1],descending=True)[:8]].tolist():
        yid=int(((half[1][row]-target[1][row]).square()*weights[1][row]).argmax())
        opp=d[:,yid]*x[row];opp/=opp.sum()
        action=torch.zeros(70,device='cuda');action[0]=.5
        ix=torch.where(choices[row]==0,0,last[row]+choices[row]+1)
        action.scatter_add_(0,ix,.5*opp)
        top=action.topk(4)
        ownhand=''.join(str(r+1)*int(n) for r,n in enumerate(c[yid].tolist()))
        examples.append(dict(row=row,history=[label(j) for j in range(69) if history[row]>>j&1],p2_hand=ownhand,
            p2_posterior=float(marginal[1][row,yid]),call=float(call[1][row,yid]),half=float(half[1][row,yid]),reply=float(reply[1][row,yid]),
            soft_reply=float(softened[1][row,yid]),teacher=float(target[1][row,yid]),
            p2_reply_gain=float(reply[1][row,yid]-half[1][row,yid]),
            conditional_p1_actions=[dict(action='CALL' if j==0 else label(j-1),prob=float(p)) for p,j in zip(top.values.tolist(),top.indices.tolist()) if p>0]))
    result=dict(metrics=metrics,examples=examples,seconds=seconds,rows=len(x),checks='scalar traversal, zero sum, bounds, and P2 reply improvement passed',
        notes=['All positions at public ply4; index56+ teachers solve full terminal game.',
               'Reply fixes P1 policy and lets P2 best-respond for one move then P1 CALL. It does not reoptimize P1.',
               'Soft reply mixes forced CALL and this best reply 50:50 at P2; no coefficient fit.',
               'Teacher is approximate. Data reused; diagnostic, not independent model selection.'])
    atomic_json(Path(a.out)/'reply_audit.json',result)
    print(json.dumps(dict(test=metrics['test_all'],seconds=seconds,examples=examples[:3]),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_half_baseline_fit_20261114');main(p.parse_args())
