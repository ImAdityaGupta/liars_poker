"""Observe the PBSs queried by the second alternating half-step without changing play."""
import torch
from scripts.pbs55_query_learning import frontier_queries,QueryCapture

@torch.no_grad()
def halfstep_policies(engine):
    """Predict the first (global-seat0) regret update; leave strategies/regrets intact.

    Only call at a genuine neural refresh. Any raw-cache writes are overwritten
    by that same refresh when the actual update runs.
    """
    assert engine.refresh_now
    q0,q1,v=engine.backup(None if engine.values else 0)
    if engine.a==0:
        regrets=(engine.reg0+q0-v[0][:,None]).clamp_min(0)
        return engine.normalize(regrets,engine.legal0,engine.uniform0,1),engine.p1
    regrets=(engine.reg1+q1-(q1*engine.p1).sum(2,keepdim=True)).clamp_min(0)
    return engine.p0,engine.normalize(regrets,engine.legal1,engine.uniform1,2)

@torch.no_grad()
def second_half_queries(engine,n,generator):
    return frontier_queries(engine,n,generator,policies=halfstep_policies(engine))


class BothPhaseCapture(QueryCapture):
    def capture(self,engine,n):
        for phase in (0,1):
            q=frontier_queries(engine,n,self.generator) if phase==0 else second_half_queries(engine,n,self.generator)
            if q is not None:
                q['query_phase']=torch.full((len(q['last']),),phase,dtype=torch.long)
                self.record(q)
