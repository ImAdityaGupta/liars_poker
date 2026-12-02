import itertools
import numpy as np
import pytest
import torch
from scripts.diagnose_pbs_opening_actions import integrate


class Rows:
    def __init__(self, k, cutoff=None):
        self.k, self.cutoff = k, cutoff

    def covers(self, h):
        return h.bit_length() == self.k or self.cutoff is None or h.bit_count() < self.cutoff

    def rows(self, histories):
        out=torch.zeros(len(histories),3,self.k+1,dtype=torch.float64)
        for i,hist in enumerate(histories):
            legal=[0]+list(range(hist.bit_length()+1,self.k+1))
            for hand in range(3):
                weights=np.array([1+(hand+1)*(a+1)+(hist%3) for a in legal],dtype=float)
                out[i,hand,legal]=torch.from_numpy(weights/weights.sum())
        return out


def enumerate_values(rows,d,t,action):
    h=len(d);lo=np.zeros(h);tail=np.zeros(h);call=np.zeros(h)
    def recurse(history,x,y,prob,i,j):
        actor=history.bit_count()%2;last=history.bit_length()-1
        win=float(t[i,j,last]) if actor==1 else 1-float(t[i,j,last])
        if not rows[actor].covers(history):return 0.,prob,prob*win
        p=rows[actor].rows([history])[0,j if actor else i].numpy()
        l=prob*p[0]*win;q=b=0.
        for a in range(history.bit_length()+1,t.shape[-1]+1):
            ll,qq,bb=recurse(history|(1<<(a-1)),x,y,prob*p[a],i,j)
            l+=ll;q+=qq;b+=bb
        return l,q,b
    for i,j in itertools.product(range(h),repeat=2):
        l,q,b=recurse(1<<(action-1),None,None,float(d[i,j]/d[i].sum()),i,j)
        lo[i]+=l;tail[i]+=q;call[i]+=l+b
    return lo,tail,call


@pytest.mark.parametrize('batch',[1,7,128])
@pytest.mark.parametrize('cutoff',[None,2,3])
def test_counterfactual_values_match_full_hand_pair_enumeration(batch,cutoff):
    d=torch.tensor([[1.,2.,0.],[2.,3.,1.],[0.,1.,2.]],dtype=torch.float64)
    t=torch.tensor(np.random.default_rng(7).integers(0,2,(3,3,4)),dtype=torch.float64)
    rows=[Rows(4,cutoff),Rows(4,cutoff)]
    result=integrate(rows,d,t,[1,2,4],batch=batch)
    for n,a in enumerate([1,2,4]):
        lo,tail,proxy=enumerate_values(rows,d,t,a)
        np.testing.assert_allclose(result['lower'][n],lo,atol=1e-12)
        np.testing.assert_allclose(result['tail'][n],tail,atol=1e-12)
        np.testing.assert_allclose(result['call_proxy'][n],proxy,atol=1e-12)
        np.testing.assert_allclose(result['upper'][n],lo+tail,atol=1e-12)
    assert result['mass_error']<1e-12


def test_same_hand_values_independent_of_its_opening_action_frequency():
    class NoRootRows(Rows):
        def rows(self,histories):
            assert all(h != 0 for h in histories), 'Counterfactual must bypass the root mixture'
            return super().rows(histories)
    d=torch.ones(3,3);t=torch.ones(3,3,3)
    out=integrate([NoRootRows(3),NoRootRows(3)],d,t,[1,2,3])
    assert max(max(x) for x in out['tail'])==0
