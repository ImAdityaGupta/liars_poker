import numpy as np
import torch
from scripts.run_pbs_short_hybrid_calibration import next_call_values
from scripts.run_pbs_prefix_control import prefix_value


def test_next_call_control_matches_explicit_joint_enumeration():
    gen=torch.Generator().manual_seed(20112026)
    truth=torch.randint(0,2,(3,3,7),generator=gen).double()
    joint=torch.rand(2,3,3,generator=gen,dtype=torch.float64);joint/=joint.sum((1,2),keepdim=True)
    p=torch.rand(2,8,3,generator=gen,dtype=torch.float64);p[:,1:4]=0;p/=p.sum(1,keepdim=True)
    last=torch.tensor([2,2])
    for actor in (0,1):
        for seat in (0,1):
            values,prob=next_call_values(joint,p,actor,seat,truth,last)
            for b in range(2):
                expected=[];mass=[]
                for action in range(8):
                    numerator=den=0.
                    for x in range(3):
                        for y in range(3):
                            w=float(joint[b,x,y]*p[b,action,x if actor==0 else y]);den+=w
                            real=truth[x,y,2 if action==0 else action-1]
                            win=(1-real if actor==seat else real) if action==0 else (real if actor==seat else 1-real)
                            numerator+=w*float(win)
                    expected.append(numerator/den if den else 0.);mass.append(den)
                torch.testing.assert_close(values[b],torch.tensor(expected,dtype=torch.float64))
                torch.testing.assert_close(prob[b],torch.tensor(mass,dtype=torch.float64))
                corrections=(prob[b]*values[b]).sum()-values[b]
                assert abs(float((prob[b]*corrections).sum()))<1e-12


def test_prefix_value_uses_correct_seat_and_call_signs():
    truth=torch.zeros(3,3,7,dtype=torch.float64);truth[:,:,2]=1
    joint=torch.ones(1,3,3,dtype=torch.float64)/9
    state=dict(done=False,history=7,joint=joint,seat=0,controls=[0.,.13])
    assert abs(prefix_value(state,truth)-1.13)<1e-12
    p=torch.zeros(1,2,3);p[:,0]=.25;p[:,1]=.75
    state.update(seat=1,remaining={7:(np.array([0,4]),p,p)})
    # Calling the true claim loses; raising false claim then receiving CALL loses.
    assert abs(prefix_value(state,truth)-.13)<1e-12
    truth[:,:,3]=1
    assert abs(prefix_value(state,truth)-.88)<1e-12
