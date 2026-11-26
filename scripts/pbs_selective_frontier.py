"""Two extra plies at selected PUBLIC frontiers, with all actions retained.

Selection uses a PBS and is common to every private hand. Unselected leaves
and expanded leaves have the same actor because expansions have even length.
The current-belief engine can therefore use its existing exact HALF0 service.
"""
from itertools import combinations
import torch
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs18_value_v2 import valid_range


class SelectiveFrontierTree(SharedMassTree):
    def __init__(self, deal, truth, last, actor, base_depth=2, extensions=()):
        if base_depth<2 or base_depth%2:
            raise ValueError('Base block depth must be positive and even')
        self.d,self.t,self.last,self.actor=deal,truth,last,actor
        self.device=deal.device;self.h=len(deal);self.k=truth.shape[-1]
        self.remaining=self.k-last-1;self.base_depth=base_depth
        self.extensions=tuple(sorted(set(map(int,extensions))))
        self.depth=base_depth+(2 if self.extensions else 0)
        masks={sum(1<<i for i in cs) for n in range(min(base_depth,self.remaining)+1)
               for cs in combinations(range(self.remaining),n)}
        for mask in self.extensions:
            if mask.bit_count()!=base_depth or mask not in masks:
                raise ValueError('Invalid expansion frontier')
            for n in (1,2):
                masks.update(mask|sum(1<<i for i in cs)
                    for cs in combinations(range(mask.bit_length(),self.remaining),n))
        masks=sorted(masks,key=lambda m:(m.bit_count(),m));self.masks=masks;self.n=len(masks)
        index={m:i for i,m in enumerate(masks)};selected=set(self.extensions)
        lasts=[last if not m else last+m.bit_length() for m in masks]
        actors=[(actor+m.bit_count())%2 for m in masks]
        parent=[];child=[];column=[];self.levels=[];boundary=[]
        def ids(x):return torch.tensor(x,device=deal.device,dtype=torch.long)
        for level in range(self.depth+1):
            nodes=[i for i,m in enumerate(masks) if m.bit_count()==level]
            calls=[];raises=[];edges=[]
            for node in nodes:
                terminal=lasts[node]==self.k-1
                leaf=level==self.depth or (level==base_depth and masks[node] not in selected)
                if leaf and not terminal:
                    boundary.append(node);continue
                if lasts[node]>=0:
                    edge=len(parent);calls.append(edge);edges.append(edge)
                    parent.append(node);child.append(-1);column.append(0)
                for claim in range(lasts[node]+1,self.k):
                    target=masks[node]|(1<<(claim-last-1))
                    assert target in index
                    edge=len(parent);raises.append(edge);edges.append(edge)
                    parent.append(node);child.append(index[target]);column.append(claim+1)
            self.levels.append(dict(nodes=ids(nodes),calls=ids(calls),raises=ids(raises),
                edges=ids(edges),actor=(actor+level)%2))
        self.parent,self.child,self.column=map(ids,(parent,child,column))
        self.lasts,self.actors,self.boundary=map(ids,(lasts,actors,boundary))
        self.e=len(parent);self.shared_calls=True
        self.degrees=torch.bincount(self.parent,minlength=self.n).to(deal.dtype)
        self.offsets=torch.cat((self.degrees.new_zeros(1),self.degrees.cumsum(0)[:-1])).long()
        self.uniform=(1/self.degrees[self.parent])[None,:,None].expand(1,-1,self.h)
        self.claim_u=(2*truth.permute(2,0,1)-1)*deal[None];self.call_u=[];self.call_groups=[]
        for level in self.levels:
            ii=level['calls'];latest=self.lasts[self.parent[ii]]
            self.call_groups.append([(int(c),ii[latest==c]) for c in latest.unique().cpu().tolist()])
        assert all(masks[i].bit_count()%2==0 for i in boundary)


@torch.no_grad()
def frontier_features(tree, policy, x, y):
    """Cheap public/counterfactual importance signals; no deep answer included."""
    reach=tree.reaches(policy,x,y);ii=tree.boundary
    a,b=reach[0][:,ii],reach[1][:,ii]
    root_mass=(x*(y@tree.d.T)).sum(-1,keepdim=True)
    joint_mass=((a@tree.d)*b).sum(-1)/root_mass.clamp_min(1e-30)
    # Include unilateral-deviation reach, not only current joint reach. A
    # currently unlikely own action can still be an important deviation.
    cf0=((x[:,None]@tree.d)*b).sum(-1)/root_mass.clamp_min(1e-30)
    cf1=((a@tree.d)*y[:,None]).sum(-1)/root_mass.clamp_min(1e-30)
    entropy=[]
    for raw in (a,b):
        q=raw/raw.sum(-1,keepdim=True).clamp_min(1e-30)
        entropy.append(-(q*q.clamp_min(1e-30).log()).sum(-1))
    remaining=tree.k-tree.lasts[ii]-1
    # Exact added edges: CALL/raises at the frontier, its children, and forced
    # CALLs after a final maximum claim. Distinct public frontiers don't overlap.
    cost=remaining*(remaining+5)/2
    return dict(masks=[tree.masks[i] for i in ii.cpu().tolist()],
        reach=joint_mass,cfmax=torch.maximum(cf0,cf1),
        entropy=(entropy[0]+entropy[1])/2,cost=cost)


def select_frontiers(features, count, method, seed=1818, edge_budget=None):
    masks=features['masks'];count=min(count,len(masks))
    if method=='bundle':
        if edge_budget is None:raise ValueError('Complete root-action bundles need an edge budget')
        groups={}
        for i,m in enumerate(masks):groups.setdefault(m & -m,[]).append(i)
        scored=[]
        for key,ids in groups.items():
            cost=int(features['cost'][ids].sum())
            importance=float(features['reach'][0,ids].sum())
            scored.append((importance/max(cost,1)**.5,key,ids,cost))
        selected=[];used=0
        for _,key,ids,cost in sorted(scored,reverse=True):
            if used+cost<=edge_budget:
                selected.extend(masks[i] for i in ids);used+=cost
        return selected
    if method=='random':
        ids=torch.randperm(len(masks),generator=torch.Generator().manual_seed(seed))
    else:
        reach=features['reach'][0].cpu();cf=features['cfmax'][0].cpu()
        cost=features['cost'].float().cpu();entropy=features['entropy'][0].cpu()
        if method=='reach':score=reach
        elif method=='cf':score=cf
        elif method=='cost':score=(.5*reach+.5*cf)/cost.clamp_min(1).sqrt()
        elif method=='entropy':score=reach*entropy
        elif method=='refute':score=features['refute'][0].cpu()
        elif method=='refute_cf':score=features['refute_cf'][0].cpu()
        elif method in ('probe','probe_cf'):score=features[method][0].cpu()
        else:raise ValueError(method)
        ids=torch.argsort(score,descending=True,stable=True)
    selected=[];used=0
    for i in ids.tolist():
        cost=int(features['cost'][i])
        if edge_budget is not None and used+cost>edge_budget:continue
        selected.append(masks[i]);used+=cost
        if len(selected)>=count:break
    return selected


def filter_frontiers(features,keep):
    """Keep a public subset while preserving each feature's batch dimension."""
    ids=torch.as_tensor([i for i,m in enumerate(features['masks']) if keep(m)],dtype=torch.long)
    result={'masks':[features['masks'][i] for i in ids.tolist()]}
    for key,value in features.items():
        if key=='masks':continue
        result[key]=value[ids.to(value.device)] if value.ndim==1 else value[:,ids.to(value.device)]
    return result


@torch.no_grad()
def half_refutation(tree,policy,x,y,net,counterfactual=False):
    """Exact gain from refuting HALF0's assumed CALL, within a small probe.

    HALF0 mixes CALL with a best action against CALL. After each signalled
    raise, let its opponent choose CALL or a higher raise, assuming a final
    CALL. This gain is nonnegative and weighted by the branch's actual joint
    reach. Each opponent action is chosen by its own hand and the conditional
    opponent range; there is no per-deal clairvoyant action choice.
    """
    assert len(x)==1, 'The diagnostic currently uses one root at a time'
    reach=tree.reaches(policy,x,y);actor=(tree.actor+tree.base_depth)%2
    xx,yy=(r[:,tree.boundary][0] for r in reach)
    if actor:xx,yy=yy,xx
    if counterfactual:
        # Remove the acting player's earlier action probabilities. Otherwise
        # a promising alternative it currently avoids receives zero priority.
        # The opponent's range/reach still follows its observed public actions.
        xx=(x if actor==0 else y).expand_as(xx)
    call=net.call_payoff if actor==0 else net.call_payoff.transpose(1,2)
    d=tree.d if actor==0 else tree.d.T
    lasts=tree.lasts[tree.boundary]
    gain=xx.new_zeros(len(xx))
    # Baseline choice only needs the opponent's normalized likelihood; the
    # compatible-hand denominator is action-independent and can be omitted.
    for last in lasts.unique().tolist():
        ids=torch.where(lasts==last)[0];own,opp=xx[ids],yy[ids]
        payoff=torch.cat((call[last:last+1],-call[last+1:]),0)
        q=(valid_range(opp)[None]@payoff.transpose(1,2)).transpose(0,1)
        choice=q.argmax(1)+last
        for raised in range(last+1,tree.k):
            factors=.5*own*(choice==raised)
            active=factors.sum(1)>0
            if not bool(active.any()):continue
            # Opponent CALL: +call[raised]. Opponent raise b, then the original
            # actor calls: -call[b]. Keep opponent information sets intact.
            response=torch.cat((call[raised:raised+1],-call[raised+1:]),0)
            values=(factors[active][None]@response).transpose(0,1)
            improvement=(values.max(1).values-values[:,0]).clamp_min(0)
            gain[ids[active]]+=(improvement*opp[active]).sum(1)
    root_mass=(x*(y@tree.d.T)).sum()
    return gain[None]/root_mass.clamp_min(1e-30)
