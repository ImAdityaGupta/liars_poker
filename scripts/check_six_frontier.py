"""Independent control-variate checks; no training writes."""
import json,time
import torch
from scripts.label_six_frontier import setup
from scripts.pbs_matrix_action_control import MatrixActionControl
from scripts.pbs30_range_eval import action_marginal
from scripts.pbs_match_controls import action_correction
from scripts.pbs_six_frontier_study import OUT,atomic

@torch.no_grad()
def main():
    d,t,c,net=setup();torch.manual_seed(341);control=MatrixActionControl(t,net.experts);errors=[];mean_corrections=[]
    for actor in (0,1):
        joint=(d.double()*torch.rand_like(d.double()));joint/=joint.sum();joint=joint[None]
        last=torch.tensor([18],device=d.device);cols=torch.arange(t.shape[-1]+1,device=d.device)[None]
        legal=cols>19;legal[:,0]=True
        p=torch.rand(1,t.shape[-1]+1,len(d),device=d.device);p*=legal[:,:,None];p/=p.sum(1,keepdim=True)
        probs=action_marginal(joint,p,actor);probs/=probs.sum(1,keepdim=True)
        for defender in (0,1):
            got=control.baselines([1<<18],joint,p,probs,cols,legal,last,actor,torch.tensor([defender],device=d.device))
            manual=torch.full_like(got,.5)
            for a in [0,20,30,69]:
                w=joint[0]*(p[0,a,:,None] if actor==0 else p[0,a,None,:]);w/=w.sum()
                if a==0:u=float((w*(1-2*t[:,:,18])).sum());u=u if actor==defender else -u
                else:
                    if actor==0:w=w.T
                    pay=[1-2*t[:,:,a-1],net.experts[a-1,0].mean(0),net.experts[a-1,1].mean(0)]
                    u=float(torch.stack([(w*z).sum(1) for z in pay]).max(0).values.sum());u=u if defender==1-actor else -u
                manual[0,a,0]=(1+u)/2;errors.append(float(abs(manual[0,a,0]-got[0,a,0])))
            correction=0.
            for a in range(t.shape[-1]+1):correction+=probs[0,a]*action_correction(probs,got,torch.tensor([a],device=d.device))[0,0]
            mean_corrections.append(float(abs(correction)))
    assert max(errors)<2e-6 and max(mean_corrections)<1e-12
    result=dict(passed=True,max_manual_error=max(errors),max_expected_correction=max(mean_corrections),both_actor_and_scored_seat=True)
    atomic(OUT/'control_check.json',result);print(json.dumps(result))
if __name__=='__main__':main()
