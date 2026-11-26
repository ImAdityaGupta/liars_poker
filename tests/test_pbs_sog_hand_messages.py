import torch
from scripts.pbs_sog_hand_messages import HandMessages


def test_blocker_messages_equal_explicit_conditional_sums():
    torch.manual_seed(218);d=torch.rand(4,4,dtype=torch.float64)
    net=HandMessages(10,d,3,torch.rand(4,4,8,dtype=d.dtype),width=5).double()
    p=torch.rand(3,4,dtype=d.dtype);p[0,:2]=0
    v=torch.rand(3,4,5,dtype=d.dtype)
    for transpose in (False,True):
        matrix=d.T if transpose else d
        expected=[]
        for b in range(3):
            row=[]
            for i in range(4):
                weight=matrix[i]*p[b];row.append((weight[:,None]*v[b]).sum(0)/weight.sum())
            expected.append(torch.stack(row))
        torch.testing.assert_close(net.conditional(p,v,transpose),torch.stack(expected))
