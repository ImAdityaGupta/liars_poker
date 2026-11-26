"""Sparse actual-continuation improvement of an exactly backed-up opening.

The defender is frozen. Counterfactual values integrate its private hand before
maximizing over attacker actions. Unmeasured leaves retain a CALL proxy during
construction; all played attacker continuations use the actual receding D1.
Unmeasured exits use a CALL proxy; actual scoring always plays both policies.
"""
import numpy as np
import torch
from scripts.pbs_cached_opening_attack import CachedOpeningAttack


class ContinuationOpeningAttack(CachedOpeningAttack):
    @torch.no_grad()
    def __init__(self, plan, d, truth, defender, *, allow_unknown=False, handoff=False, **kw):
        super().__init__(plan, d, truth, defender, **kw)
        self.deal = (d if defender == 0 else d.T).to(self.dtype)/d.sum()
        self.reach = self.p.new_zeros(self.n, self.p.shape[1]); self.reach[0] = 1
        for level in self.levels:
            for es in level['raises'].split(self.chunk):
                r = self.reach[self.parent[es]]
                if level['actor'] == self.seat: r = r * self.p[self.local[es]]
                self.reach[self.child[es]] = r
        self.boundary = torch.where(self.degrees == 0)[0]
        self.patches = {}
        self.allowed = self.degrees > 0
        if allow_unknown:self.allowed[:] = True
        # Attacker frontiers are always admitted. Their current construction
        # proxy is CALL until a continuation vector is measured.
        for level in self.levels:
            if level['actor'] != self.seat:
                self.allowed[level['nodes']] = True
        self.stop_column=truth.shape[-1]+1
        self.stop=torch.zeros(self.n,dtype=torch.bool,device=self.device)
        if handoff:
            for level in self.levels:
                if level['actor']==self.seat:continue
                es=level['raises'];unknown=self.degrees[self.child[es]]==0
                self.stop[self.parent[es[unknown]]]=True
        self.stop_nodes=torch.where(self.stop)[0]
        self.stop_index=torch.full((self.n,),-1,dtype=torch.long,device=self.device)
        self.stop_index[self.stop_nodes]=torch.arange(len(self.stop_nodes),device=self.device)
        self.stop_call=self.p.new_zeros(len(self.stop_nodes),self.h)
        for claim in self.last[self.stop_nodes].unique().tolist():
            ids=self.stop_nodes[self.last[self.stop_nodes]==claim]
            for ns in ids.split(self.chunk):self.stop_call[self.stop_index[ns]]=self.reach[ns]@self.false[claim]
        self.stop_values=self.stop_call.clone()
        self.boundary=torch.where((self.degrees==0)|self.stop)[0]

    @torch.no_grad()
    def patch(self, history, conditional_values):
        node = self.plan.index[int(history)]
        assert self.degrees[node] == 0 or self.stop[node]
        v = torch.as_tensor(conditional_values, device=self.device, dtype=self.dtype)
        assert v.shape == (self.h,) and torch.isfinite(v).all()
        # No attacker realization factor belongs in a reusable leaf value.
        mass = self.reach[node] @ self.deal
        self.patches[node] = v * mass
        if self.stop[node]:self.stop_values[self.stop_index[node]]=v*mass
        self.allowed[node] = True

    @torch.no_grad()
    def backward(self, *, fixed_actions=None, call_reference=False):
        value = self.p.new_zeros(self.n, self.h)
        actions = torch.zeros(self.n, self.h, dtype=torch.uint8, device=self.device)
        if fixed_actions is not None: fixed_actions = fixed_actions.to(self.device)
        for level in reversed(self.levels):
            target = level['actor'] == self.seat
            nodes = level['nodes']; active = nodes[self.degrees[nodes] > 0]
            for claim, ids in level['frontier']:
                for ns in ids.split(self.chunk):
                    value[ns] = self.reach[ns] @ (self.true[claim] if target else self.false[claim])
            if not call_reference:
                # Patches are few, whereas the boundary can contain millions.
                ids = [n for n in self.patches if self.masks[n].bit_count() % 2 == level['actor']
                       and n >= int(nodes[0]) and n <= int(nodes[-1])]
                if ids: value[ids] = torch.stack([self.patches[n] for n in ids])
            if not len(active): continue
            if not target: value[active] = 0. if fixed_actions is not None else -torch.inf
            for claim, ids in level['calls']:
                for es in ids.split(self.chunk):
                    par = self.parent[es]; r = self.reach[par]
                    if target: r = r * self.p[self.local[es]]
                    qcall = r @ (self.true[claim] if target else self.false[claim])
                    value[par] = qcall if target or fixed_actions is None else torch.where(fixed_actions[par] == 0, qcall, 0.)
            if not target and fixed_actions is not None:
                # Calls initialize values; raises replace only their own hand rows.
                for es in level['raises'].split(self.chunk):
                    par = self.parent[es]; ch = self.child[es]
                    take = fixed_actions[par] == self.column[es, None]
                    value.index_add_(0, par, torch.where(take, value[ch], 0.))
                actions[active] = fixed_actions[active]
                stops=active[self.stop[active]]
                sv=(self.stop_call if call_reference else self.stop_values)[self.stop_index[stops]]
                value[stops]=torch.where(fixed_actions[stops]==self.stop_column,sv,value[stops])
                continue
            for es in level['raises'].split(self.chunk):
                par = self.parent[es]; ch = self.child[es]; q = value[ch]
                if target: value.index_add_(0, par, q)
                else:
                    q = torch.where(self.allowed[ch, None], q, -torch.inf)
                    value.scatter_reduce_(0, par[:, None].expand_as(q), q, reduce='amax', include_self=True)
            if not target:
                stops=active[self.stop[active]]
                sv=self.stop_values[self.stop_index[stops]]
                value[stops]=torch.maximum(value[stops],sv)
                choices = torch.full((len(nodes), self.h), 255, dtype=torch.uint8, device=self.device)
                for es in level['raises'].split(self.chunk):
                    par = self.parent[es]; ch = self.child[es]
                    best = self.allowed[ch, None] & (value[ch] >= value[par])
                    cols = torch.where(best, self.column[es, None], 255).to(torch.uint8)
                    choices.scatter_reduce_(0, (par-nodes[0])[:, None].expand_as(cols), cols, reduce='amin', include_self=True)
                for claim, ids in level['calls']:
                    for es in ids.split(self.chunk):
                        par = self.parent[es]
                        choices[par-nodes[0]] = torch.where(self.reach[par] @ self.false[claim] >= value[par], 0, choices[par-nodes[0]])
                actions[active] = choices[active-nodes[0]]
                actions[stops]=torch.where(sv>=value[stops],self.stop_column,actions[stops])
        assert torch.isfinite(value[0]).all()
        if fixed_actions is None: self.actions = actions
        return float(value[0].double().sum())

    @torch.no_grad()
    def distribution(self, *, explore=0.):
        """Exact frontier probabilities; epsilon only selects training leaves."""
        own = self.p.new_zeros(self.n, self.h); own[0] = 1
        for level in self.levels:
            if explore and level['actor']!=self.seat:
                allowed_count=self.p.new_ones(len(level['nodes']))
                ee=level['raises']
                allowed_count.index_add_(0,self.parent[ee]-level['nodes'][0],self.allowed[self.child[ee]].to(self.dtype))
            for es in level['raises'].split(self.chunk):
                par = self.parent[es]; ch = self.child[es]; r = own[par]
                if level['actor'] != self.seat:
                    p = (self.actions[par] == self.column[es, None]).to(self.dtype)
                    if explore:
                        # No exploration mass is assigned to forbidden unknown
                        # defender nodes. A D1 handoff already covers those moves.
                        p=(1-explore)*p+explore*self.allowed[ch,None]/allowed_count[par-level['nodes'][0],None]
                    r = r*p
                own[ch] = r
        boundary_own=own[self.boundary]
        stops=self.stop[self.boundary]
        boundary_own[stops]*=(self.actions[self.boundary[stops]]==self.stop_column).to(self.dtype)*(1-explore)
        mass = self.p.new_zeros(len(self.boundary))
        for begin in range(0, len(mass), self.chunk):
            ns = self.boundary[begin:begin+self.chunk]
            mass[begin:begin+self.chunk] = ((self.reach[ns] @ self.deal)*boundary_own[begin:begin+self.chunk]).sum(1)
        return mass.double().cpu().numpy(), boundary_own.cpu()

    @torch.no_grad()
    def joint(self, node, own=None):
        # Return native P1 x P2 orientation, normalized within this frontier.
        j = self.deal.double()*self.reach[node].double()[:, None]
        if own is not None: j = j*own.to(self.device).double()[None]
        if self.seat == 1: j = j.T
        z = j.sum()
        assert z > 0
        return j/z

    def exported(self):
        active = torch.where((self.plan.actors != self.seat) & (self.plan.degrees > 0))[0]
        return dict(defender=self.seat, stop_column=self.stop_column,histories=[self.masks[i] for i in active.tolist()],
                    actions=self.actions[active.to(self.device)].cpu())


class FrozenOpeningThenD1:
    def __init__(self, saved, target, d1):
        self.seat = 1-target.seat
        self.index = {h:i for i,h in enumerate(saved['histories'])}
        self.actions = saved['actions'].to(target.search.d.device)
        self.tail, self.k = d1, target.search.t.shape[-1]
        self.stop_column=saved.get('stop_column',self.k+1)

    def tensor_probabilities(self, histories, actor):
        assert actor == self.seat
        rows=[]
        for h in histories:
            tail=torch.zeros(len(self.actions[0]),dtype=torch.bool,device=self.actions.device)
            prefix=0
            for claim in range(h.bit_length()):
                if h>>claim&1:
                    if prefix in self.index:tail|=self.actions[self.index[prefix]]==self.stop_column
                    prefix|=1<<claim
            if h in self.index:
                act=self.actions[self.index[h]].long();tail|=act==self.stop_column
                p=torch.nn.functional.one_hot(act.clamp_max(self.k), self.k+1).float()
                if tail.any():p[tail]=self.tail.tensor_probabilities([h],actor)[0][tail]
                rows.append(p)
            else: rows.append(self.tail.tensor_probabilities([h], actor)[0])
        return torch.stack(rows)


@torch.no_grad()
def rollout_vectors(d, truth, players, history, joint, attacker, rng, count, batch=32):
    """Unbiased all-attacker-hand CF outcome samples with exact CALL controls.

    Sampling is over public actions only. Every compatible deal is integrated;
    no policy sees the opponent hand. The control includes all actions before
    sampling, so it remains unbiased even for deterministic attacker choices.
    Returns attacker-hand joint contribution (NOT conditional values).
    """
    device=d.device; k=truth.shape[-1]; tt=truth.double().permute(2,0,1)
    # For a raise, the next player CALLs in the baseline.
    wins = [1-tt, tt]  # indexed by next calling actor, P1 win
    outputs=[]
    for begin in range(0,count,batch):
        n=min(batch,count-begin); histories=[int(history)]*n
        j=joint.double()[None].expand(n,-1,-1).clone()
        correction=j.new_zeros(n, d.shape[attacker]); result=torch.zeros_like(correction)
        alive=list(range(n))
        while alive:
            for actor in (0,1):
                ids=[i for i in alive if histories[i].bit_count()%2==actor]
                if not ids: continue
                if actor==attacker and getattr(players[actor],'exact_d1_call_ties',False):
                    # The deployed D1 clips values to <=1 and breaks ties in
                    # favour of CALL. If CALL already wins for every supported
                    # attacker hand, no hypothetical defender replies are needed.
                    lasts=torch.tensor([histories[i].bit_length()-1 for i in ids],device=device)
                    jj=j[ids];marg=jj.sum(2 if attacker==0 else 1)
                    call_win=1-tt[lasts]
                    cf=(jj*call_win).sum(2 if attacker==0 else 1)
                    certain=((marg<=0)|(cf>=marg*(1-1e-12))).all(1).cpu().tolist()
                    for local,i in enumerate(ids):
                        if certain[local]:
                            result[i]=cf[local]+correction[i];alive.remove(i)
                            players[actor].certain_call_skips=getattr(players[actor],'certain_call_skips',0)+1
                    ids=[i for local,i in enumerate(ids) if not certain[local]]
                    if not ids:continue
                hs=[histories[i] for i in ids]
                unique=list(dict.fromkeys(hs)); index={h:i for i,h in enumerate(unique)}
                queried=players[actor].tensor_probabilities(unique,actor).double()
                p=queried[[index[h] for h in hs]].transpose(1,2)
                p=p/p.sum(1,keepdim=True)
                jj=j[ids]
                marginal=jj.sum(2 if actor==0 else 1)
                prob=(p*marginal[:,None]).sum(2);prob/=prob.sum(1,keepdim=True)
                cs=prob.cpu().numpy().cumsum(1)
                chosen=np.array([min(int(np.searchsorted(c,rng.random())),k) for c in cs])
                choice=torch.as_tensor(chosen,device=device)
                # Action baseline includes its action likelihood, giving a CF
                # vector for each attacker hand before normalization.
                raise_win=wins[1-actor]
                if attacker==1:raise_win=1-raise_win
                if actor==attacker:
                    expected=torch.einsum('bxy,axy->bax' if attacker==0 else 'bxy,axy->bay',jj,raise_win)
                    base_raise=expected*p[:,1:]
                else:
                    base_raise=torch.einsum('bxy,bay,axy->bax' if attacker==0 else 'bxy,bax,axy->bay',jj,p[:,1:],raise_win)
                last=torch.tensor([h.bit_length()-1 for h in hs],device=device)
                call_win=wins[actor][last]
                if attacker==1:call_win=1-call_win
                likelihood=p[:,0,:,None] if actor==0 else p[:,0,None,:]
                base_call=(jj*likelihood*call_win).sum(2 if attacker==0 else 1)
                bases=torch.cat((base_call[:,None],base_raise),1)
                q=prob[torch.arange(len(ids),device=device),choice]
                picked=bases[torch.arange(len(ids),device=device),choice]
                correction[ids]+=bases.sum(1)-picked/q[:,None]
                pp=p[torch.arange(len(ids),device=device),choice]
                nextj=jj*(pp[:,:,None] if actor==0 else pp[:,None,:])/q[:,None,None]
                j[ids]=nextj
                for local,i in enumerate(ids):
                    a=int(chosen[local])
                    if a==0:
                        result[i]=(nextj[local]*call_win[local]).sum(1 if attacker==0 else 0)+correction[i]
                        alive.remove(i)
                    else: histories[i]|=1<<(a-1)
        outputs.append(result.cpu())
    return torch.cat(outputs)
