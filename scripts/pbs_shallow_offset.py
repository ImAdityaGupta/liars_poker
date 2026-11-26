"""Offline-only matched fitting around precomputed restricted-game values."""
import torch
from scripts.pbs_deterministic_features import ActionFeatureValue


class ShallowOffsetValue(ActionFeatureValue):
    def __init__(self,d,t,c,offset='shallow',**kw):
        super().__init__(d,t,c,offset='features',**kw)
        assert offset in ('half','shallow')
        self.shallow_offset=offset
        self.input_size+=2*self.h
        self.trunk[0]=torch.nn.Linear(self.input_size,self.width,device=d.device,dtype=d.dtype)

    def from_cached(self,f,m0,m1):
        b=f[:,-2*self.h:] if self.shallow_offset=='shallow' else f[:,self.half_inputs-2*self.h:self.half_inputs]
        return self.compose(self.trunk(f),b[:,:self.h],b[:,self.h:],m0,m1)

    def features(self,*args,**kw):
        raise RuntimeError('Offline probe: append precomputed shallow values to ActionFeatureValue inputs.')

    def config(self):
        return dict(kind=self.kind,width=self.width,offset=self.shallow_offset,offline_shallow=True,
                    shallow_updates=getattr(self,'shallow_updates',128),features='action envelopes plus two-action/forced-CALL values')


class CurriculumValue(ActionFeatureValue):
    """Deployable action-feature model; only its training targets differ."""
    def __init__(self,d,t,c,offset='control',**kw):
        super().__init__(d,t,c,offset='features',**kw)
        assert offset in ('control','curriculum')
        self.curriculum_arm=offset

    def config(self):
        return dict(kind=self.kind,width=self.width,offset='features',curriculum_arm=self.curriculum_arm)
