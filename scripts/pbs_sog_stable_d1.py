"""Actual-policy D1 with normalized replies and the tensor evaluator's ties."""
import numpy as np
from scripts.pbs_sog_evaluation import ActualPopulation,ActualD1
from scripts.pbs_block_response_service import BlockD1


class StableActualPopulation(ActualPopulation):
    def query(self,histories):
        missing=set()
        for h in map(int,histories):
            while h not in self.probs:
                missing.add(h)
                if h==0:break
                h^=1<<(h.bit_length()-1)
        for depth in sorted({h.bit_count() for h in missing}):
            hs=sorted(h for h in missing if h.bit_count()==depth)
            for h in hs:
                if h not in self.reaches:
                    prior=h^(1<<(h.bit_length()-1));r=self.reaches[prior].copy()
                    if prior.bit_count()%2==self.seat:r*=self.probs[prior][:,h.bit_length()]
                    self.reaches[h]=r
            if depth%2==self.seat:
                values=self.policy.tensor_probabilities(hs,self.seat).double().cpu().numpy()
                totals=values.sum(-1,keepdims=True)
                assert np.isfinite(values).all() and (totals>0).all() and values.min()>=0
                assert np.max(np.abs(totals-1))<1e-4,'Defender supplied malformed policy rows'
                values/=totals
                for h,p in zip(hs,values):self.probs[h]=p
            else:
                empty=np.zeros((self.h,self.k+1))
                for h in hs:self.probs[h]=empty


class StableBlockD1(BlockD1):
    def choices(self,histories):
        missing=[int(h) for h in histories if int(h) not in self.cache]
        super().choices(histories)
        for h in missing:
            q=np.minimum(self.q[h],1.)
            self.q[h]=q
            self.cache[h]=(q>=q.max(1,keepdims=True)-1e-12).argmax(1)
        return np.stack([self.cache[int(h)] for h in histories])


class StableActualD1(ActualD1):
    def __init__(self,target):self.attack=StableBlockD1(StableActualPopulation(target))
