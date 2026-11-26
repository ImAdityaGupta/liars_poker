"""Exact restricted attackers from a defender's opening realization moments.

Attacker optimizes its available early decisions and then always CALLs. The
defender never leaves its saved four-ply opening. No hidden draw is revealed,
and there is no approximate continuation or particle posterior in this score.
The input mean is E[defender own reach * action probability], not a pointwise
average policy. Floating-point source moments retain their original precision.
"""
import time
from math import comb
import numpy as np
import torch


def behavioral_realization_mean(tree,behavior,chunk=8192):
    """Realization-equivalent moments of a behavioral four-ply opening.

    In particular this recovers a hidden-iterate mixture from its correctly
    reach-weighted average strategy; it does not average pointwise policies.
    """
    mean=torch.zeros((tree.e,tree.h),dtype=torch.float32)
    def read(ids):
        return behavior[ids].float() if isinstance(behavior,torch.Tensor) else torch.from_numpy(np.asarray(behavior[ids.numpy()]).copy()).float()
    for depth in range(4):
        lv=tree.levels[depth];nodes=lv['nodes'];edges=lv['edges']
        previous=None
        if depth>=2:
            histories=[[j for j in range(tree.k) if tree.masks[int(n)]>>j&1] for n in nodes]
            if depth==2:previous=torch.tensor([h[0] for h in histories])
            else:previous=torch.tensor([int(tree.offsets[1+h[0]])+h[1]-h[0] for h in histories])
        for part in edges.split(chunk):
            values=read(part)
            if previous is not None:values*=read(previous[tree.parent[part]-nodes[0]])
            mean[part]=values
    return mean


@torch.no_grad()
def hybrid_realization_mean(tree,tables,spec,counts,chunk=256):
    """Convert published behavioral prefix tables to own-reach moments on CPU."""
    from liars_poker.training.hybrid_prefix import PrefixLayout
    mean=torch.zeros((tree.e,tree.h),dtype=torch.float32)
    for depth in range(4):
        layout=PrefixLayout(spec,depth,'cpu')
        hands=layout.lookup[(counts.long()*layout.codes).sum(1)]
        assert bool((hands>=0).all()) and len(hands)==tree.h
        nodes=tree.levels[depth]['nodes']
        histories=[[j for j in range(tree.k) if tree.masks[int(n)]>>j&1] for n in nodes]
        codes=torch.tensor([sum(comb(c,j+1) for j,c in enumerate(h)) for h in histories])
        first=torch.tensor([h[0] if h else 0 for h in histories])
        second=torch.tensor([h[1] if len(h)>1 else 0 for h in histories])
        lasts=tree.lasts[nodes]
        for last in lasts.unique().tolist():
            selected=(lasts==last).nonzero().flatten()
            width=tree.k if depth==0 else tree.k-last
            local=torch.arange(width)
            for start in range(0,len(selected),chunk):
                ix=selected[start:start+chunk];nn=nodes[ix]
                indices=layout.starts[codes[ix],None,None]+hands[None,:,None]*width+local[None,None,:]
                values=tables[depth][indices];total=values.sum(2,keepdim=True)
                probs=torch.where(total>0,values/total.clamp_min(1e-30),torch.full_like(values,1/width))
                # Published PrefixModel returns log probabilities, then evaluator softmaxes.
                probs=probs.log().softmax(2)
                if depth==2:probs*=mean[first[ix]][:,:,None]
                if depth==3:
                    earlier=tree.offsets[1+first[ix]]+second[ix]-first[ix]
                    probs*=mean[earlier][:,:,None]
                edges=tree.offsets[nn,None]+local[None]
                mean[edges]=probs.transpose(1,2)
    return mean


class OpeningCallAttack:
    def __init__(self, tree, mean, defender, chunk=4096):
        assert tree.last == -1 and tree.actor == 0 and tree.depth >= 4
        assert tree.d.device.type == 'cpu'
        self.tree, self.mean, self.defender, self.chunk = tree, mean, defender, chunk
        assert mean.shape == (tree.e, tree.h)
        d=tree.d.double();d=d/d.sum()
        truth=tree.t.double().permute(2,0,1)
        self.deal=d if defender==0 else d.T
        self.true=d[None]*truth
        self.false=d[None]*(1-truth)
        if defender==1:
            self.true=self.true.transpose(1,2).contiguous()
            self.false=self.false.transpose(1,2).contiguous()
        self.incoming=torch.full((tree.n,),-1,dtype=torch.long)
        raises=(tree.child>=0).nonzero().flatten()
        self.incoming[tree.child[raises]]=raises
        self.choices={};self.q={};self.values={}

    def moments(self, ids):
        if isinstance(self.mean,torch.Tensor):return self.mean[ids].double()
        return torch.from_numpy(np.asarray(self.mean[ids.numpy()]).copy()).double()

    def contractions(self, rows, claims, true):
        """Group identical terminal payoff matrices; matrix-multiply all rows."""
        out=torch.empty((len(rows),self.tree.h),dtype=torch.float64)
        matrices=self.true if true else self.false
        for claim in claims.unique().tolist():
            selected=(claims==claim).nonzero().flatten()
            for start in range(0,len(selected),self.chunk):
                ix=selected[start:start+self.chunk]
                out[ix]=self.moments(rows[ix]) @ matrices[claim]
        return out

    def target_level(self, depth, child=None):
        """Sum target actions; target likelihood is already in terminal moments."""
        tr=self.tree;lv=tr.levels[depth];nodes=lv['nodes']
        assert lv['actor']==self.defender
        v=torch.zeros((len(nodes),tr.h),dtype=torch.float64)
        calls,raises=lv['calls'],lv['raises']
        if len(calls):
            q=self.contractions(calls,tr.lasts[tr.parent[calls]],True)
            v.index_add_(0,tr.parent[calls]-nodes[0],q)
        if len(raises):
            if child is None:
                # The attacker's next decision is a forced CALL after this raise.
                q=self.contractions(raises,tr.column[raises]-1,False)
            else:q=child[tr.child[raises]-tr.levels[depth+1]['nodes'][0]]
            v.index_add_(0,tr.parent[raises]-nodes[0],q)
        self.values[depth]=v
        return v

    def attacker_level(self,depth,child,fixed=None):
        tr=self.tree;lv=tr.levels[depth];nodes,edges=lv['nodes'],lv['edges']
        assert lv['actor']!=self.defender
        q=torch.full((len(edges),tr.h),-torch.inf,dtype=torch.float64)
        calls,raises=lv['calls'],lv['raises']
        if len(calls):
            previous=self.incoming[tr.parent[calls]]
            assert bool((previous>=0).all())
            q[calls-edges[0]]=self.contractions(previous,tr.lasts[tr.parent[calls]],False)
        if len(raises):q[raises-edges[0]]=child[tr.child[raises]-tr.levels[depth+1]['nodes'][0]]
        par=tr.parent[edges]-nodes[0]
        best=torch.full((len(nodes),tr.h),-torch.inf,dtype=torch.float64)
        best.scatter_reduce_(0,par[:,None].expand(-1,tr.h),q,reduce='amax',include_self=True)
        candidates=torch.where(q==best[par],tr.column[edges,None],tr.k+1)
        choices=torch.full((len(nodes),tr.h),tr.k+1,dtype=torch.long)
        choices.scatter_reduce_(0,par[:,None].expand(-1,tr.h),candidates,reduce='amin',include_self=True)
        assert bool((choices<=tr.k).all())
        if fixed is not None:
            # Fixed public-history/own-hand choices may replace any subset.
            for row,node in enumerate(nodes.tolist()):
                action=fixed.get(int(tr.masks[node]))
                if action is None:continue
                action=torch.as_tensor(action,dtype=torch.long)
                start=int(tr.offsets[node]);degree=int(tr.degrees[node])
                columns=tr.column[start:start+degree]
                match=columns[:,None]==action[None]
                assert bool((match.sum(0)==1).all()),'Illegal fixed attacker action'
                selected=match.long().argmax(0)+start-int(edges[0])
                best[row]=q[selected,torch.arange(tr.h)]
                choices[row]=action
        self.choices[depth]=choices;self.q[depth]=q;self.values[depth]=best
        return best

    def solve(self,one_decision=False,fixed=None):
        began=time.perf_counter()
        deepest=self.defender if one_decision else 2+self.defender
        v=self.target_level(deepest)
        for depth in range(deepest-1,-1,-1):
            v=(self.target_level(depth,v) if self.tree.levels[depth]['actor']==self.defender
               else self.attacker_level(depth,v,fixed))
        attacker_win=float(v[0].sum())
        assert -1e-6<=attacker_win<=1+1e-6
        return dict(defender=self.defender,defender_win_percent=100*(1-attacker_win),
                    attacker_win_percent=100*attacker_win,seconds=time.perf_counter()-began,
                    attacker_decisions=(0 if self.defender==0 else 1) if one_decision else 1+self.defender,
                    root_attacker_mass_values=v[0].tolist(),
                    method='Exact hand/hidden-opening-iterate integration; attacker optimizes early decisions then CALLs; no suffix used')

    def surviving_prefix_mass(self):
        """Probability of a nonterminal three-raise scoring prefix.

        Call solve(fixed=actual_early_choices) first. Forced CALL after the
        highest claim is terminal in the scorer and is excluded here too.
        """
        tr=self.tree;nodes=tr.levels[3]['nodes']
        nodes=nodes[tr.lasts[nodes]<tr.k-1]
        histories=[[j for j in range(tr.k) if tr.masks[int(n)]>>j&1] for n in nodes]
        total=0.;masses=[]
        for start in range(0,len(nodes),self.chunk):
            nn=nodes[start:start+self.chunk]
            hs=torch.tensor(histories[start:start+self.chunk])
            if self.defender==0:
                own=self.incoming[nn]
                allowed=self.choices[1][hs[:,0]]==hs[:,1,None]+1
            else:
                parent=tr.parent[self.incoming[nn]];own=self.incoming[parent]
                ids=parent-tr.levels[2]['nodes'][0]
                allowed=(self.choices[0][0][None]==hs[:,0,None]+1)&(self.choices[2][ids]==hs[:,2,None]+1)
            mass=self.moments(own)@self.deal
            part=(mass*allowed).sum(1);masses.append(part)
            total+=float(part.sum())
        assert -1e-6<=total<=1+1e-6
        self.prefix_nodes=nodes;self.prefix_masses=torch.cat(masses)
        return total

    def safe_last_raise_bound(self):
        """P1 defender: P2 may raise at action4, then commits to CALL at6.

        Regardless of P1's unknown action5, P2 wins whenever its action4 is the
        highest true claim in the deal. Other outcomes receive lower bound0.
        Maxima are after integrating hidden target hands/iterates. This is a
        guaranteed attack-payoff lower bound, not an exact gameplay score.
        """
        assert self.defender==0
        began=time.perf_counter();tr=self.tree;lv=tr.levels[3];nodes=lv['nodes']
        rows=self.incoming[nodes];lasts=tr.lasts[nodes]
        best=self.contractions(rows,lasts,False)
        choices=torch.zeros_like(best,dtype=torch.long)
        truth=tr.t.double().permute(2,0,1)
        later=torch.zeros_like(truth[0],dtype=torch.bool)
        guaranteed=torch.zeros_like(truth)
        for claim in reversed(range(tr.k)):
            guaranteed[claim]=truth[claim]*(~later)*self.deal
            later|=truth[claim].bool()
        for claim in range(tr.k):
            selected=(lasts<claim).nonzero().flatten()
            for ids in selected.split(self.chunk):
                value=self.moments(rows[ids])@guaranteed[claim]
                improve=value>best[ids]
                choices[ids]=torch.where(improve,claim+1,choices[ids])
                best[ids]=torch.maximum(best[ids],value)
        self.choices[3]=choices;self.values[3]=best
        child=self.target_level(2,best);child=self.attacker_level(1,child)
        v=self.target_level(0,child);attack=float(v[0].sum())
        return dict(defender=0,defender_win_upper_bound_percent=100*(1-attack),
            attacker_win_lower_bound_percent=100*attack,seconds=time.perf_counter()-began,
            method='P2 optimizes first response and bounded second response; then CALLs. Highest-true-claim event guarantees a win independently of P1 suffix. This is a bound, not the exact score.')

    def optimistic_defender_tail_bound(self):
        """Tighten the fixed safe attacker bound using defender information sets.

        Freeze both P2 decisions from safe_last_raise_bound(). Give P1 a perfect
        action5 response to those decisions, then force P2 CALL at6. Optimizing
        P1 per own hand (not per deal) upper-bounds the actual unknown P1 suffix.
        Private opening iterates provide no extra information about P2's hand
        conditional on P1's own hand and public history against this fixed P2.
        """
        assert self.defender==0 and 3 in self.choices
        began=time.perf_counter();tr=self.tree
        first=self.choices[1].clone();second=self.choices[3].clone()
        fixed={int(tr.masks[int(node)]):first[i] for i,node in enumerate(tr.levels[1]['nodes'])}
        base=self.solve(fixed=fixed)['defender_win_percent']/100
        nodes=tr.levels[3]['nodes'];incoming=self.incoming[nodes]
        histories=torch.tensor([[j for j in range(tr.k) if tr.masks[int(n)]>>j&1] for n in nodes])
        allowed=first[histories[:,0]]==histories[:,1,None]+1
        delta=0.;root_actions=0
        for claim in range(tr.k):
            mask=(second==claim+1)&allowed
            selected=mask.any(1).nonzero().flatten()
            root_actions+=len(selected)
            for ids in selected.split(self.chunk):
                opponent=mask[ids].double()
                best=opponent@self.false[claim].T
                for raise_claim in range(claim+1,tr.k):
                    best=torch.maximum(best,opponent@self.true[raise_claim].T)
                own=self.moments(incoming[ids])
                new_value=(own*best).sum()
                old_value=0.
                for previous in histories[ids,2].unique().tolist():
                    group=(histories[ids,2]==previous).nonzero().flatten()
                    old_value+=(own[group]*(opponent[group]@self.true[previous].T)).sum()
                delta+=float(new_value-old_value)
        upper=base+delta
        return dict(defender=0,defender_win_upper_bound_percent=100*upper,
                    attacker_win_lower_bound_percent=100*(1-upper),seconds=time.perf_counter()-began,
                    public_root_raise_pairs=root_actions,
                    method='Fixed legal P2 attack from highest-true bound; P1 receives an optimal information-set-correct response at action5, then P2 CALLs. Upper bound on actual P1 win rate, not its exact score.')
