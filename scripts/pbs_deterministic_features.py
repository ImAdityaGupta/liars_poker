"""Cheap legal action envelopes, using only public beliefs and one's own hand."""
import torch
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs18_value_v2 import valid_range


def action_envelope(deal, call, last, x, y, actor, categories):
    if actor == 1:
        deal, call, x, y = deal.T, call.transpose(1, 2), y, x
    u = torch.cat((call[last:last+1], -call[last+1:]), 0)
    q = torch.einsum('bj,aij->bai', y, u)/(y@deal.T)[:, None].clamp_min(1e-30)
    best = q.max(1).values
    runner = q.topk(min(2, q.shape[1]), dim=1).values[:, -1]
    # Gap to runner-up, gap to CALL, fraction within 0.1 utility of best.
    parts = [best-runner, best-q[:, 0], (q >= best[:, None]-.1).to(q.dtype).mean(1)]
    for category in range(6):
        mask = categories[last+1:] == category
        parts.append(q[:, 1:][:, mask].max(1).values if bool(mask.any()) else -torch.ones_like(best))
    return torch.stack(parts, 1).flatten(1)


class ActionFeatureValue(HalfCallValue):
    """Same sized models in both arms; zero extra inputs in the control."""
    def __init__(self, d, t, c, offset='features', **kw):
        super().__init__(d, t, c, offset='half', **kw)
        assert offset in ('control', 'features')
        self.feature_arm = offset
        self.half_inputs = self.input_size
        self.input_size += 9*self.h
        self.trunk[0] = torch.nn.Linear(self.input_size, self.width, device=d.device, dtype=d.dtype)

    def features(self, last, x, y, actor):
        f, x, y, unused = super().features(last, x, y, actor)
        actor = torch.as_tensor(actor, device=x.device).long().expand(len(x))
        extra = x.new_empty((len(x), 9*self.h))
        for key in (2*last+actor).unique().tolist():
            ix = torch.where(2*last+actor == key)[0]
            extra[ix] = action_envelope(self.deal, self.call_payoff, key//2, x[ix], y[ix],
                                       key % 2, self.categories[1:self.k+1].argmax(1))
        return torch.cat((f, extra), 1), x, y, unused

    def from_cached(self, f, m0, m1):
        baseline = f[:, self.half_inputs-2*self.h:self.half_inputs]
        if self.feature_arm == 'control':
            f = torch.cat((f[:, :self.half_inputs], torch.zeros_like(f[:, self.half_inputs:])), 1)
        return self.compose(self.trunk(f), baseline[:, :self.h], baseline[:, self.h:], m0, m1)

    def config(self):
        return dict(kind=self.kind, width=self.width, offset=self.feature_arm, alpha=.5,
                    features='acting-hand legal action envelopes')
