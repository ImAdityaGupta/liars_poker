"""Alternative coherent CALL/M leaves. Frozen models; no private-hand gate.

The range gate is one public scalar per PBS, shared by both value heads.
Changing it during CFR makes this a value-oracle experiment, not a fixed
zero-sum-game convergence guarantee. Exact CALL remains a separate action.
"""
import torch
from torch import nn
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue


def features(counts):
    return torch.cat((torch.ones_like(counts[:, :1]),
        torch.nn.functional.one_hot(counts.long(), 5).to(counts).flatten(1)), 1)


class StructuredM(nn.Module):
    def __init__(self, deal, truth, counts, base, kind='rank16'):
        super().__init__()
        self.kind = kind
        self.register_buffer('deal', deal)
        self.register_buffer('call_utility', 1-2*truth.permute(2, 0, 1))
        self.register_buffer('base', base.detach().clone().clamp(-1, 1))
        claims, h, _ = base.shape
        if kind.startswith('rank'):
            rank = int(kind[4:])
            u, s, vh = torch.linalg.svd(base, full_matrices=False)
            self.left = nn.Parameter(u[:, :, :rank]*s[:, None, :rank].sqrt())
            self.right = nn.Parameter(vh[:, :rank]*s[:, :rank, None].sqrt())
        elif kind == 'features':
            f = features(counts)
            self.register_buffer('features', f)
            inverse = torch.linalg.pinv(f)
            self.weights = nn.Parameter(inverse[None]@base@inverse.T)
        elif kind == 'ranges':
            # Mean of the experts initially equals the original payoff exactly.
            noise = .05*(1-base.abs())*torch.randn_like(base).tanh()
            self.experts = nn.Parameter(torch.stack((base+noise, base-noise), 1))
            self.gate_own = nn.Parameter(.02*torch.randn_like(base[:, 0]))
            self.gate_other = nn.Parameter(.02*torch.randn_like(base[:, 0]))
            self.gate_bias = nn.Parameter(base.new_zeros(claims))
        else:
            raise ValueError(kind)

    def matrices(self):
        if self.kind.startswith('rank'):return (self.left@self.right).clamp(-1, 1)
        if self.kind == 'features':return (self.features[None]@self.weights@self.features.T).clamp(-1, 1)
        return self.experts.clamp(-1, 1)

    def gate(self, last, own, opponent):
        a, b = own.sum(-1, keepdim=True), opponent.sum(-1, keepdim=True)
        own = own/torch.where(a > 0, a, 1.)
        opponent = opponent/torch.where(b > 0, b, 1.)
        return torch.sigmoid((own*self.gate_own[last]).sum(-1)+
            (opponent*self.gate_other[last]).sum(-1)+self.gate_bias[last])

    def predict(self, last, x, y, actor, bounded=True):
        own = torch.where(actor[:, None] == 0, x, y)
        other = torch.where(actor[:, None] == 0, y, x)
        m = self.matrices()[last]
        if self.kind == 'ranges':
            g = self.gate(last, own, other)[:, None, None]
            m = g*m[:, 0]+(1-g)*m[:, 1]
        u = m*self.deal
        call = self.call_utility[last]*self.deal
        qc = torch.bmm(call, other[:, :, None]).squeeze(-1)
        qm = torch.bmm(u, other[:, :, None]).squeeze(-1)
        choose = (qm >= qc).to(x.dtype)
        va = torch.maximum(qc, qm)/(other@self.deal.T).clamp_min(1e-30)
        vo = -(torch.bmm((own*choose)[:, None], u)+
               torch.bmm((own*(1-choose))[:, None], call)).squeeze(1)
        vo = vo/(own@self.deal).clamp_min(1e-30)
        return torch.cat((torch.where(actor[:, None] == 0, va, vo),
                          torch.where(actor[:, None] == 0, vo, va)), 1)

    @torch.no_grad()
    def compile_static(self, truth):
        assert self.kind != 'ranges'
        result = ChoiceMatrixValue(self.deal, truth)
        result.correction.copy_(self.matrices()-self.call_utility)
        result.prepare()
        return result

    @torch.no_grad()
    def prepare(self):
        # The inherited search constructor needs these static, actor-relative
        # arrays. RangeChoiceEngine replaces contractions with both experts.
        self.call_payoff = self.matrices().mean(1)*self.deal
        self.weighted_experts = self.matrices()*self.deal[None, None]


def load_model(path, d, t, c):
    item = torch.load(path, map_location=d.device, weights_only=False)
    if item.get('kind') == 'ranges':
        net = StructuredM(d, t, c, item['state']['base'], 'ranges').to(d.device)
        net.load_state_dict(item['state']);net.prepare()
    else:
        net = ChoiceMatrixValue(d, t)
        net.correction.data.copy_(item['model']['correction'].to(d));net.prepare()
    return net.eval().requires_grad_(False)
