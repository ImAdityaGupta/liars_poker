"""69-claim PBS game and history-safe fixed opponents."""
from pathlib import Path
from math import comb
from collections import OrderedDict
import numpy as np
import torch
from liars_poker.core import possible_starting_hands
from liars_poker.env import rules_for_spec
from liars_poker.training.cfr_plus_69 import SPEC
from scripts.pbs30_runtime import new_model
from scripts.pbs30_batched_eval import EvaluationSearch as BaseSearch

class EvaluationSearch(BaseSearch):
    def numerical_batch(self,last,actor):
        # The opening has exactly one PBS, not a batch of independent beliefs.
        return 1 if last<0 else self.canonical_batch

    def solve(self,last,actor,*args,**kwargs):
        # Bound graph memory at69 claims. Reuse within a group, evict between
        # different trees; three large captured graphs can exhaust the GPU.
        if self.engines and any(key[:2]!=(last,actor) for key in self.engines):
            self.clear()
        return super().solve(last,actor,*args,**kwargs)

BASE=Path('artifacts/cfr69_opening_rollout_bench_20261020')
S=Path('artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i/average_policy')
MU=Path('artifacts/cfr69_mu_meta_20261026/solve_mu11/snapshot_04000')
RHO=Path('artifacts/cfr69_rho07_extended_20261028/solve_rho07/snapshot_05000')

def game69(device='cpu'):
    hands=possible_starting_hands(SPEC);rules=rules_for_spec(SPEC)
    c=np.array([[h.count(r) for r in range(1,7)] for h in hands])
    total=c[:,None,:]+c[None,:,:];d=np.zeros((len(c),len(c)),np.float64)
    for i,x in enumerate(c):
        for j,y in enumerate(c):
            if (x+y>4).any():continue
            d[i,j]=np.prod([comb(4,int(n)) for n in x])/comb(24,4)*np.prod([comb(4-int(n),int(m)) for n,m in zip(x,y)])/comb(20,4)
    t=np.stack([np.logical_and.reduce([total[:,:,r-1]>=n for r,n in rules.claim_requirements(k)]) for k in range(69)],axis=-1)
    assert d.shape==(126,126) and t.shape==(126,126,69) and abs(d.sum()-1)<1e-12
    return tuple(torch.tensor(a,device=device,dtype=torch.float32) for a in (d,t,c))

class Opponent69:
    def __init__(self,tag,device='cuda'):
        from liars_poker.serialization import load_policy
        self.tag=tag;self.device=torch.device(device);self.cache=OrderedDict()
        path=S if tag=='best' else BASE/('base_policy' if tag=='B' else 'j_policy')
        assert tag in ('B','J','best')
        self.policy,self.spec=load_policy(str(path));assert self.spec==SPEC
        self.hands=possible_starting_hands(SPEC)
        encoded=self.policy.encoder.encode_hands(self.hands,())
        assert encoded.shape==(126,75),'Reference feature layout changed'
        self.features=torch.as_tensor(encoded[:,:6],device=device)
        self.models=[self.policy._model(s).to(device).eval() for s in (0,1)]
        self.prefix=None
        if tag=='best':
            from liars_poker.training.frozen_prefix import FrozenMRPrefix
            self.prefix=FrozenMRPrefix(MU,RHO,self.features,device=device)

    @torch.no_grad()
    def tensor_probabilities(self,histories,actor):
        n=len(histories);k=69;h=126;result=torch.empty((n,h,70),device=self.device)
        for depth in sorted(set(v.bit_count() for v in histories)):
            positions=[i for i,v in enumerate(histories) if v.bit_count()==depth]
            assert depth%2==actor
            for start in range(0,len(positions),256):
                ids=positions[start:start+256];bits=np.array([[(histories[i]>>c)&1 for c in range(k)] for i in ids],np.float32)
                history=torch.as_tensor(bits,device=self.device).repeat_interleave(h,0)
                hand=torch.arange(h,device=self.device).repeat(len(ids))
                if self.prefix is not None and depth<4:
                    p=self.prefix.probs_ids(history,hand,depth)
                else:
                    logits=self.models[actor](torch.cat((self.features[hand],history),1))
                    last=torch.as_tensor([histories[i].bit_length()-1 for i in ids],device=self.device).repeat_interleave(h)
                    logits[:,1:].masked_fill_(torch.arange(k,device=self.device)[None]<=last[:,None],-torch.inf)
                    logits[:,0].masked_fill_(last<0,-torch.inf)
                    p=torch.softmax(logits,1)
                result[torch.as_tensor(ids,device=self.device)]=p.reshape(len(ids),h,70)
        return result

    def probabilities(self,histories,actor):
        missing=list(dict.fromkeys(h for h in histories if h not in self.cache))
        if missing:
            p=self.tensor_probabilities(missing,actor).cpu().numpy()
            for hid,row in zip(missing,p):self.cache[hid]=row
        result=[self.cache[h] for h in histories]
        while len(self.cache)>8192:self.cache.popitem(last=False)
        return result
