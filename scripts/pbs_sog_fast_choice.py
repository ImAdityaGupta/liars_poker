"""Avoid computing discarded actor values when backing up the other player."""
import torch
from scripts.pbs_sog_explicit_choice import ExplicitChoiceEngine
from scripts import pbs_sog as sog


class FastExplicitChoiceEngine(ExplicitChoiceEngine):
    def leaf_actions(self,rx,ry,p,seat):
        if seat==self.tree.actor:return super().leaf_actions(rx,ry,p,seat)
        own=rx if self.tree.actor==0 else ry;leaf=self.choice_leaf
        if leaf.padded and len(own):
            weighted=[own.new_zeros(leaf.shape) for _ in (0,1)]
            for a in (0,1):weighted[a].reshape(-1,len(self.d))[leaf.positions]=own*p[:,a]
            value=-torch.bmm(weighted[0],leaf.exact)-torch.bmm(weighted[1],leaf.learned)
            return value.reshape(-1,len(self.d))[leaf.positions],None
        value=torch.empty_like(own)
        for ids,exact,learned in leaf.groups:
            value[ids]=-(own[ids]*p[ids,0])@exact-(own[ids]*(p[ids,1]))@learned
        return value,None


class FastExplicitChoiceSearch(sog.SOGSearch):
    """Same policy as ExplicitChoiceSearch; skip unused value contractions."""
    def solve(self,*args,**kwargs):
        original=sog.SOGEngine;sog.SOGEngine=FastExplicitChoiceEngine
        try:return super().solve(*args,**kwargs)
        finally:sog.SOGEngine=original
