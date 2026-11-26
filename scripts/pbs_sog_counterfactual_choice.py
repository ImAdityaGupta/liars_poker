"""A continuation average defined even for zero incoming own-hand reach.

For positive incoming hand weights the fixed root factor cancels from the
behavioral average. At zero weight, retain the learned counterfactual strategy
instead of reverting the entire frontier to 50/50. This is an isolated target
definition experiment, not an adopted policy change.
"""
from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine
from scripts import pbs_sog as sog


class CounterfactualChoiceEngine(FastExplicitChoiceEngine):
    relative_frontier_average=True

    def accumulate_frontier_average(self,unit_reaches,weight):
        if not len(self.tree.boundary):return
        actor=self.tree.actor
        own=unit_reaches[actor][:,self.tree.boundary]
        if self.protected is not None and actor!=self.protected:
            own=own*self.gadget_p[:,1,None,:]
        own=own.reshape(-1,len(self.d))
        self.choice_sum.add_(weight*own[:,None]*self.choice_p)


class CounterfactualChoiceSearch(sog.SOGSearch):
    def solve(self,*args,**kwargs):
        previous=sog.SOGEngine;sog.SOGEngine=CounterfactualChoiceEngine
        try:return super().solve(*args,**kwargs)
        finally:sog.SOGEngine=previous
