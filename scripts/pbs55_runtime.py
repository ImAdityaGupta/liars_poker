"""Six-rank 5v5 PBS runtime; frozen showdown 74k is evaluation only."""
from pathlib import Path
from math import comb
import numpy as np
import torch
from liars_poker.core import GameSpec, possible_starting_hands
from liars_poker.env import rules_for_spec
from scripts.pbs30_runtime import Engine, new_model
from scripts.pbs69_runtime import EvaluationSearch

SPEC=GameSpec(6,4,5,('RankHigh','Pair','TwoPair','Trips','FullHouse','Quads'),True)
REFERENCE=Path('artifacts/pbs55_20261105/reference74k_import/average_policy')

def game55(device='cpu'):
    hands=possible_starting_hands(SPEC);rules=rules_for_spec(SPEC)
    c=np.array([[hand.count(r) for r in range(1,7)] for hand in hands])
    d=np.zeros((len(c),len(c)),np.float64)
    for i,x in enumerate(c):
        first=np.prod([comb(4,int(v)) for v in x])/comb(24,5)
        for j,y in enumerate(c):
            if (x+y>4).any():continue
            d[i,j]=first*np.prod([comb(4-int(a),int(b)) for a,b in zip(x,y)])/comb(19,5)
    total=c[:,None,:]+c[None,:,:]
    t=np.stack([np.logical_and.reduce([total[:,:,r-1]>=n for r,n in rules.claim_requirements(k)]) for k in range(len(rules.claims))],axis=-1)
    assert d.shape==(246,246) and t.shape==(246,246,69) and abs(d.sum()-1)<1e-12
    assert np.allclose(d,d.T,atol=1e-15)
    return tuple(torch.tensor(v,device=device,dtype=torch.float32) for v in (d,t,c))

class TargetEngine(Engine):
    """Preserve regret updates and averaged VALUES; omit unused policy average."""
    def step(self):
        tree=self.tree;model=self.net if len(tree.boundary) else None
        for s in (0,1):
            r=tree.reaches(self.p,self.x,self.y);v,q=tree.backup(self.p,r,model=model)
            if s==0 and self.values:
                for player,mass in enumerate((self.y@tree.d.T,self.x@tree.d)):
                    self.targets[player].add_(self.counter*v[player][:,0]/mass.clamp_min(1e-30))
            ix=self.masks[s]
            regret_q=tree.regret_q(q[s]) if hasattr(tree,'regret_q') else q[s]
            self.reg[:,ix]=(self.reg[:,ix]+regret_q[:,ix]-v[s][:,tree.parent[ix]]).clamp_min(0)
            self.p.copy_(tree.normalize_strategy(self.reg))
        self.counter.add_(1)
        self.chosen.copy_(torch.where((self.counter==self.draws)[:,None,None],self.p,self.chosen))

class TrainingSearch(EvaluationSearch):
    engine_class=TargetEngine

class Opponent55:
    tag='showdown_5v5_74000'
    def __init__(self,path=REFERENCE,device='cuda'):
        from liars_poker.serialization import load_policy
        self.policy,self.spec=load_policy(str(path));assert self.spec==SPEC
        self.device=torch.device(device);self.hands=possible_starting_hands(SPEC)
        encoded=self.policy.encoder.encode_hands(self.hands,())
        assert encoded.shape==(246,75)
        self.features=torch.as_tensor(encoded[:,:6],device=device)
        self.models=[self.policy._model(s).to(device).eval() for s in (0,1)]
        assert all(type(m).__name__=='PrefixModel' for m in self.models),'Missing hybrid prefix'

    @torch.no_grad()
    def tensor_probabilities(self,histories,actor):
        h,k=len(self.hands),69;n=len(histories)
        result=torch.empty((n,h,k+1),device=self.device)
        for start in range(0,n,128):
            hs=histories[start:start+128]
            assert all(int(v).bit_count()%2==actor for v in hs)
            bits=np.array([[(int(v)>>j)&1 for j in range(k)] for v in hs],np.float32)
            history=torch.as_tensor(bits,device=self.device).repeat_interleave(h,0)
            features=self.features.repeat(len(hs),1)
            logits=self.models[actor](torch.cat((features,history),1))
            last=torch.as_tensor([int(v).bit_length()-1 for v in hs],device=self.device).repeat_interleave(h)
            logits[:,1:].masked_fill_(torch.arange(k,device=self.device)[None]<=last[:,None],-torch.inf)
            logits[:,0].masked_fill_(last<0,-torch.inf)
            result[start:start+len(hs)]=torch.softmax(logits,1).reshape(len(hs),h,k+1)
        return result
