"""Independent range-conditioned last-claim games, batched on the GPU.

There is no pooling of beliefs: each batch member has its own joint initial
distribution, policies, regrets and payoff matrix. The policy class forgets
earlier actions, so its occupancy-regret optimizer is NOT perfect-recall CFR.
"""
import torch


class BatchedRangeGames:
    def __init__(self, deal, truth, batch, *, start_state=1, initial_policy=None):
        self.d, self.t = deal, truth
        self.b, self.h, self.k = batch, len(deal), truth.shape[-1]
        self.start = start_state
        assert 0 <= start_state <= self.k
        self.call = 1 - 2 * truth.permute(2, 0, 1)
        ar = torch.arange(self.k+1, device=deal.device)
        self.legal = ar[None] > ar[:, None]
        self.legal[:, 0] = True; self.legal[0, 0] = False
        uniform = self.legal.to(deal.dtype)
        uniform /= uniform.sum(-1, keepdim=True)
        self.initial_policy = (uniform[None, :, None].expand(2, -1, self.h, -1).clone()
                               if initial_policy is None else initial_policy.clone())
        assert self.initial_policy.shape == (2, self.k+1, self.h, self.k+1)
        torch.testing.assert_close(self.initial_policy.sum(-1), torch.ones_like(self.initial_policy[..., 0]), rtol=3e-5, atol=3e-6)
        assert not (self.initial_policy * ~self.legal[None, :, None]).any()
        self.states = torch.full((batch,), start_state, dtype=torch.long, device=deal.device)
        self.actors = torch.zeros_like(self.states)
        self.ids = torch.arange(batch, device=deal.device)
        self.joint = (deal / deal.sum())[None].expand(batch, -1, -1).clone()

    def configure(self, states, actors, x, y):
        assert states.shape == actors.shape == (self.b,)
        assert x.shape == y.shape == (self.b, self.h)
        assert bool(((states >= self.start) & (states <= self.k)).all())
        assert bool(((actors == 0) | (actors == 1)).all())
        assert bool(torch.isfinite(x).all() & torch.isfinite(y).all())
        assert bool((x >= 0).all() & (y >= 0).all())
        self.copy_joint(x,y)
        self.states.copy_(states); self.actors.copy_(actors)

    def copy_joint(self,x,y):
        """Graph-capturable belief construction; validate at the API boundary."""
        # Normalizing each factor first protects tiny reach products. It does
        # not alter the conditional joint distribution. Zero-reach rows use
        # the compatible chance prior, and are explicitly counted by callers.
        x = x / x.amax(-1, keepdim=True).clamp_min(torch.finfo(x.dtype).tiny)
        y = y / y.amax(-1, keepdim=True).clamp_min(torch.finfo(y.dtype).tiny)
        joint = self.d[None] * x[:, :, None] * y[:, None, :]
        mass = joint.sum((1, 2), keepdim=True)
        self.joint.copy_(torch.where(mass > 0, joint / mass.clamp_min(torch.finfo(joint.dtype).tiny), self.d[None]/self.d.sum()))

    def uniform(self):
        return self.initial_policy[None].expand(self.b, -1, -1, -1, -1).clone()

    def evaluate(self, p):
        v = self.d.new_zeros(self.b, 2, self.k+1, self.h, self.h)
        for s in range(self.k, self.start-1, -1):
            if s:
                v[:, 0, s] = p[:, 0, s, :, 0, None] * self.call[s-1]
                v[:, 1, s] = -p[:, 1, s, None, :, 0] * self.call[s-1]
            if s < self.k:
                v[:, 0, s] += torch.einsum('bia,baij->bij', p[:, 0, s, :, s+1:], v[:, 1, s+1:])
                v[:, 1, s] += torch.einsum('bja,baij->bij', p[:, 1, s, :, s+1:], v[:, 0, s+1:])
        return v

    def derivatives(self, p, values=None):
        v = self.evaluate(p) if values is None else values
        reach = torch.zeros_like(v)
        reach[self.ids, self.actors, self.states] = self.joint
        grad = torch.zeros_like(p)
        for s in range(self.start, self.k+1):
            if s:
                grad[:, 0, s, :, 0] = (reach[:, 0, s] * self.call[s-1]).sum(2)
                grad[:, 1, s, :, 0] = (reach[:, 1, s] * self.call[s-1]).sum(1)
            if s < self.k:
                grad[:, 0, s, :, s+1:] = torch.einsum('bij,baij->bia', reach[:, 0, s], v[:, 1, s+1:])
                grad[:, 1, s, :, s+1:] = -torch.einsum('bij,baij->bja', reach[:, 1, s], v[:, 0, s+1:])
                reach[:, 1, s+1:] += p[:, 0, s, :, s+1:].transpose(1, 2)[:, :, :, None] * reach[:, 0, s][:, None]
                reach[:, 0, s+1:] += p[:, 1, s, :, s+1:].transpose(1, 2)[:, :, None, :] * reach[:, 1, s][:, None]
        mass = torch.stack((reach[:, 0].sum(3), reach[:, 1].sum(2)), 1)
        return grad, mass, reach


class BatchedRangeLearner:
    def __init__(self, game):
        self.game = game
        self.prior = game.uniform(); self.p = self.prior.clone()
        self.reg = torch.zeros_like(self.p); self.sums = torch.zeros_like(self.p)
        self.count = game.d.new_zeros(())
        self.graph = None

    def reset(self):
        self.p.copy_(self.prior); self.reg.zero_(); self.sums.zero_(); self.count.zero_()

    def step(self):
        grad, mass, _ = self.game.derivatives(self.p)
        q = grad / mass[..., None].clamp_min(1e-30)
        advantage = q - (q * self.p).sum(-1, keepdim=True)
        self.sums.add_((self.count+1) * mass[..., None] * self.p)
        self.reg.add_(advantage).clamp_min_(0)
        z = self.reg * self.game.legal[None, None, :, None]
        total = z.sum(-1, keepdim=True)
        self.p.copy_(torch.where(total > 0, z / total.clamp_min(1e-30), self.prior))
        self.count.add_(1)

    def average(self):
        scale = self.sums.amax(-1, keepdim=True)
        z = self.sums / torch.where(scale > 0, scale, 1.)
        total = z.sum(-1, keepdim=True)
        return torch.where(total > 0, z/torch.where(total > 0, total, 1.), self.prior)

    def compile(self):
        self.reset(); self.step(); self.step(); torch.cuda.synchronize(); self.reset()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph): self.step()
        self.reset()

    def advance(self, n):
        for _ in range(n):
            if self.graph is None: self.step()
            else: self.graph.replay()

    def matrices(self):
        # Global P1 utility, raw per-hand pair: chance is not applied here.
        v = self.game.evaluate(self.average())
        return v[self.game.ids, self.game.actors, self.game.states]


def forward_occupancy(game, policy):
    """Exact joint occupancy under one supplied compact policy profile."""
    reach=game.d.new_zeros(game.b,2,game.k+1,game.h,game.h)
    reach[game.ids,game.actors,game.states]=game.joint
    for s in range(game.start,game.k):
        reach[:,1,s+1:]+=policy[:,0,s,:,s+1:].transpose(1,2)[:,:,:,None]*reach[:,0,s][:,None]
        reach[:,0,s+1:]+=policy[:,1,s,:,s+1:].transpose(1,2)[:,:,None,:]*reach[:,1,s][:,None]
    return reach


def backward_belief_policy(game, reference=None):
    """One backward greedy pass at frozen beliefs, followed by exact payoffs.

    With reference, beliefs are exact occupancies of that fixed policy; they
    are not refreshed as this pass changes decisions. With no reference, the
    input joint belief is reused at all future claims. Neither is a Nash
    solver. Both return valid own-hand-only policies and their exact pairwise
    terminal utilities, with no averaging of different batch members' PBSs.
    """
    occupancy=forward_occupancy(game,reference) if reference is not None else None
    p=game.uniform();v=game.d.new_zeros(game.b,2,game.k+1,game.h,game.h)
    for s in range(game.k,game.start-1,-1):
        b0=game.joint if occupancy is None else occupancy[:,0,s]
        b1=game.joint if occupancy is None else occupancy[:,1,s]
        # Counterfactual own-hand rows absent from the reference fall back to
        # this PBS's own initial belief, never a different PBS or scored hand.
        b0=torch.where(b0.sum(2,keepdim=True)>0,b0,game.joint)
        b1=torch.where(b1.sum(1,keepdim=True)>0,b1,game.joint)
        q0=game.d.new_full((game.b,game.h,game.k+1),-torch.inf)
        q1=torch.full_like(q0,-torch.inf)
        if s:
            q0[:,:,0]=(b0*game.call[s-1]).sum(2)
            q1[:,:,0]=(b1*game.call[s-1]).sum(1)
        if s<game.k:
            q0[:,:,s+1:]=torch.einsum('bij,baij->bia',b0,v[:,1,s+1:])
            q1[:,:,s+1:]=-torch.einsum('bij,baij->bja',b1,v[:,0,s+1:])
        a0=q0.argmax(-1);a1=q1.argmax(-1)
        p[:,0,s].zero_().scatter_(2,a0[:,:,None],1.)
        p[:,1,s].zero_().scatter_(2,a1[:,:,None],1.)
        # Action column is also the child state. Reading the entire value
        # buffer is safe: argmax selected CALL or a strictly later claim.
        child0=v[:,1].gather(1,a0[:,None,:,None].expand(-1,1,-1,game.h)).squeeze(1)
        child1=v[:,0].gather(1,a1[:,None,None,:].expand(-1,1,game.h,-1)).squeeze(1)
        if s:
            v[:,0,s]=torch.where(a0[:,:,None]==0,game.call[s-1],child0)
            v[:,1,s]=torch.where(a1[:,None,:]==0,-game.call[s-1],child1)
        else:
            v[:,0,s]=child0;v[:,1,s]=child1
    return p,v
