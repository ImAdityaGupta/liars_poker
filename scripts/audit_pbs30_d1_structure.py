"""Small CPU algebra/geometry audit; no change to running policy/evaluation."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs18_core import game18, Tree
from scripts.pbs30_runtime import Engine, new_model
from scripts.pbs30_evaluation import Population, D1


class UniformAuditSearch:
    """Counts requested searches without any neural work or GPU access."""
    def __init__(self, k=30):
        self.d=torch.ones(2,2)/4
        self.t=torch.zeros(2,2,k)
        self.trees={}
        self.deduplicated_rows=0
        self.calls=[]
    def tree(self,last,actor):
        if (last,actor) not in self.trees:
            self.trees[last,actor]=Tree(self.d,self.t,last,actor,depth=2)
        return self.trees[last,actor]
    def solve(self,last,actor,x,y,updates,draws=None,values=True,trace=False):
        self.calls.append(dict(last=last,rows=len(x),trace=trace))
        p=self.tree(last,actor).uniform
        return dict(sampled_policy=p.expand(len(x),-1,-1).clone(),
                    trace=p.expand(updates*len(x),-1,-1).clone() if trace else None)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(813)
    d,t,c=game18();t=t[:,:,:5]
    tree=Tree(d,t,-1,0,depth=2)
    net=new_model(d,t,c,width=16)
    x=torch.rand(2,10)+.1;x/=x.sum(1,keepdim=True)
    y=torch.rand(2,10)+.1;y/=y.sum(1,keepdim=True)
    updates=16
    got=Engine(tree,net,2,False,False).run(x,y,updates,trace=True)
    trace=got['trace'].reshape(updates,2,tree.e,tree.h)
    w=torch.arange(1,updates+1).float();w/=w.sum()
    exact=(w[:,None,None,None]*trace).sum(0)
    # Each player has only one nonforced decision in a depth-two block.
    error=float((exact-got['policy']).abs().max())
    assert error<3e-7
    opening_samples=128;T=512
    wt=np.arange(1,T+1,dtype=np.float64);wt/=wt.sum()
    expected_distinct=float((1-(1-wt)**opening_samples).sum())
    measurements=[]
    for defender,histories in ((1,[0]),(0,[1]),(0,[(1<<a) for a in range(30)])):
        search=UniformAuditSearch()
        pop=Population(search,defender,updates=2,particles=8)
        D1(pop).choices(histories)
        measurements.append(dict(defender=defender,attacker_histories=len(histories),
            solve_calls=len(search.calls),search_rows=sum(r['rows'] for r in search.calls),
            solved_blocks=pop.solved,materialized_behavior_histories=len(pop.probs),
            behavior_at_attacker_nodes=sum(h.bit_count()%2!=defender for h in pop.probs),
            states=len(pop.states),calls=search.calls))
    result=dict(average_vs_exact_linear_mixture_max_abs_error=error,
                qualification='Positive incoming hand factors; zero-factor rows need raw weighted action sums.',
                expected_distinct_opening_iterates_in_128_iid_draws=expected_distinct,
                opening_sampling_coverage_fraction=expected_distinct/T,
                geometry=measurements,
                note='Uniform mock used only to count dependency structure, not predict learned-policy speed.')
    path=Path('docs/data/pbs30_d1_structure_audit_20261104.json')
    path.write_text(json.dumps(result,indent=2)+'\n')
    for record in measurements:record.pop('calls')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
