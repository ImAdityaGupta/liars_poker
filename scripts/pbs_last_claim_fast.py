"""Exact compact-game dynamic programming, fused over private hand pairs.

This changes execution, not the last-claim policy class or its optimizer.
Every batch member retains its own joint belief and policy. CUDA kernels
evaluate complete fixed policies and propagate their exact occupancies;
batched GEMMs then form all action derivatives at once.
"""
import torch
from scripts.pbs_last_claim_batched import BatchedRangeGames, BatchedRangeLearner


def dense_derivatives(game, p, v, reach):
    start = game.start
    w0, w1 = reach[:, 0, start:], reach[:, 1, start:]
    v0, v1 = v[:, 0, start:], v[:, 1, start:]
    grad = torch.zeros_like(p)
    # (batch, own hand, state, opponent hand) @
    # (batch, own hand, opponent hand, next state).
    q0 = torch.matmul(w0.permute(0, 2, 1, 3), v1.permute(0, 2, 3, 1))
    q1 = -torch.matmul(w1.permute(0, 3, 1, 2), v0.permute(0, 3, 2, 1))
    grad[:, 0, start:, :, start:] = q0.transpose(1, 2)
    grad[:, 1, start:, :, start:] = q1.transpose(1, 2)
    call_start = max(start, 1)
    grad[:, 0, call_start:, :, 0] = (reach[:, 0, call_start:] * game.call[call_start-1:]).sum(-1)
    grad[:, 1, call_start:, :, 0] = (reach[:, 1, call_start:] * game.call[call_start-1:]).sum(-2)
    grad *= game.legal[None, None, :, None]
    mass = torch.stack((reach[:, 0].sum(-1), reach[:, 1].sum(-2)), 1)
    return grad, mass, reach


_kernels = None


def kernels():
    global _kernels
    if _kernels is not None:
        return _kernels
    import triton
    import triton.language as tl

    @triton.jit
    def value_kernel(P, C, V, H: tl.constexpr, K: tl.constexpr,
                     START: tl.constexpr, NS: tl.constexpr, NP: tl.constexpr):
        b = tl.program_id(0)
        pair = tl.program_id(1) * NP + tl.arange(0, NP)
        i, j = pair // H, pair % H
        states = START + tl.arange(0, NS)
        v0 = tl.full((NS, NP), 0., tl.float32)
        v1 = tl.full((NS, NP), 0., tl.float32)
        for s in range(K, START-1, -1):
            mask = (states[:, None] > s) & (states[:, None] <= K) & (pair[None, :] < H*H)
            p0 = tl.load(P + (((b*2)*(K+1)+s)*H+i[None, :])*(K+1)+states[:, None], mask, 0.)
            p1 = tl.load(P + (((b*2+1)*(K+1)+s)*H+j[None, :])*(K+1)+states[:, None], mask, 0.)
            z0, z1 = tl.sum(p0*v1, 0), tl.sum(p1*v0, 0)
            if s > 0:
                c = tl.load(C+(s-1)*H*H+pair, pair < H*H, 0.)
                a0 = tl.load(P+(((b*2)*(K+1)+s)*H+i)*(K+1), pair < H*H, 0.)
                a1 = tl.load(P+(((b*2+1)*(K+1)+s)*H+j)*(K+1), pair < H*H, 0.)
                z0, z1 = z0+a0*c, z1-a1*c
            v0 = tl.where(states[:, None] == s, z0[None, :], v0)
            v1 = tl.where(states[:, None] == s, z1[None, :], v1)
        mask = (states[:, None] <= K) & (pair[None, :] < H*H)
        tl.store(V+((b*2)*(K+1)+states[:, None])*H*H+pair[None, :], v0, mask)
        tl.store(V+((b*2+1)*(K+1)+states[:, None])*H*H+pair[None, :], v1, mask)

    @triton.jit
    def reach_kernel(P, J, S, A, W, H: tl.constexpr, K: tl.constexpr,
                     START: tl.constexpr, NS: tl.constexpr, NP: tl.constexpr):
        b = tl.program_id(0)
        pair = tl.program_id(1)*NP+tl.arange(0, NP)
        i, j = pair//H, pair%H
        states = START+tl.arange(0, NS)
        w0 = tl.full((NS, NP), 0., tl.float32)
        w1 = tl.full((NS, NP), 0., tl.float32)
        joint = tl.load(J+b*H*H+pair, pair < H*H, 0.)
        initial, actor = tl.load(S+b), tl.load(A+b)
        for s in range(START, K+1):
            mask = (states[:, None] < s) & (pair[None, :] < H*H)
            p0 = tl.load(P+(((b*2)*(K+1)+states[:, None])*H+i[None, :])*(K+1)+s, mask, 0.)
            p1 = tl.load(P+(((b*2+1)*(K+1)+states[:, None])*H+j[None, :])*(K+1)+s, mask, 0.)
            z0 = tl.sum(p1*w1, 0)+tl.where((s == initial) & (actor == 0), joint, 0.)
            z1 = tl.sum(p0*w0, 0)+tl.where((s == initial) & (actor == 1), joint, 0.)
            w0 = tl.where(states[:, None] == s, z0[None, :], w0)
            w1 = tl.where(states[:, None] == s, z1[None, :], w1)
        mask = (states[:, None] <= K) & (pair[None, :] < H*H)
        tl.store(W+((b*2)*(K+1)+states[:, None])*H*H+pair[None, :], w0, mask)
        tl.store(W+((b*2+1)*(K+1)+states[:, None])*H*H+pair[None, :], w1, mask)

    _kernels = value_kernel, reach_kernel
    return _kernels


class FastRangeGames(BatchedRangeGames):
    def __init__(self, *args, pair_tile=32, **kwargs):
        super().__init__(*args, **kwargs)
        self.pair_tile = pair_tile
        self.call = self.call.contiguous()

    def _args(self):
        import triton
        return dict(H=self.h, K=self.k, START=self.start,
                    NS=triton.next_power_of_2(self.k+1-self.start), NP=self.pair_tile)

    def evaluate(self, p):
        if not p.is_cuda:
            return super().evaluate(p)
        assert p.is_contiguous() and p.dtype == torch.float32
        v = self.d.new_zeros(self.b, 2, self.k+1, self.h, self.h)
        kernels()[0][(self.b, (self.h*self.h+self.pair_tile-1)//self.pair_tile)](p, self.call, v, **self._args())
        return v

    def occupancy(self, p):
        if not p.is_cuda:
            from scripts.pbs_last_claim_batched import forward_occupancy
            return forward_occupancy(self, p)
        w = self.d.new_zeros(self.b, 2, self.k+1, self.h, self.h)
        kernels()[1][(self.b, (self.h*self.h+self.pair_tile-1)//self.pair_tile)](
            p, self.joint, self.states, self.actors, w, **self._args())
        return w

    def derivatives(self, p, values=None):
        v = self.evaluate(p) if values is None else values
        return dense_derivatives(self, p, v, self.occupancy(p))


class StableRangeLearner(BatchedRangeLearner):
    """Ignore FP32-scale fictitious regret in exactly tied action rows.

    Without this, two exact kernels with different reduction orders can turn
    a 1e-7 utility difference into a pure strategy on a tied continuation.
    The tolerance is in conditional [-1, 1] utility, not reach probability.
    """
    def __init__(self, game, tie_tolerance=2e-6, prior_weight=1e-3):
        super().__init__(game)
        self.tie_tolerance = tie_tolerance
        self.prior_weight = prior_weight

    def step(self):
        grad, mass, _ = self.game.derivatives(self.p)
        q = grad / mass[..., None].clamp_min(torch.finfo(grad.dtype).tiny)
        advantage = q-(q*self.p).sum(-1, keepdim=True)
        advantage = torch.where(advantage.abs() <= self.tie_tolerance, 0., advantage)
        self.sums.add_((self.count+1)*mass[..., None]*self.p)
        self.reg.add_(advantage).clamp_min_(0)
        # Do not amplify a tiny positive regret into an arbitrary pure action.
        # This vanishing-relative-to-regret prior also stabilizes off-range rows
        # whose continuation matrices will be queried by the outer solve.
        z = self.reg*self.game.legal[None, None, :, None]+self.prior_weight*self.prior
        total = z.sum(-1, keepdim=True)
        self.p.copy_(torch.where(total > 0, z/total.clamp_min(torch.finfo(z.dtype).tiny), self.prior))
        self.count.add_(1)
