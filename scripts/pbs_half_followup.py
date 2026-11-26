"""Helpers for a matched learned-correction versus zero-correction comparison."""
import torch
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_protected_supervision import histories


class ZeroResidual(torch.nn.Module):
    """Skip dense inference while retaining the model's exact composition path."""
    def __init__(self, width):
        super().__init__(); self.width = width

    def forward(self, features):
        return features.new_zeros((len(features), self.width))


def make_model(d, t, c, saved, zero=False):
    cfg = dict(saved['model_config']); cfg.pop('alpha', None)
    net = HalfCallValue(d, t, c, **cfg).eval()
    parameters = dict(net.named_parameters())
    assert set(saved['model']) == set(parameters), 'Model parameter mismatch'
    net.load_state_dict(saved['model'], strict=False)
    if zero:
        net.trunk = ZeroResidual(2 * net.h)
    return net


def coverage(data):
    """Actual label breadth, without counting repeated captures as new histories."""
    if data is None:
        return {'rows': 0, 'strata': []}
    result = []
    for s in (0, 1, 2):
        ids = (data['stratum'] == s).nonzero().flatten()
        if not len(ids):
            result.append(dict(stratum=s, rows=0, keys=0, histories=0)); continue
        keys = torch.stack((data['last'][ids], data['actor'][ids]), 1)
        _, count = keys.unique(dim=0, return_counts=True)
        hs = histories({k: data[k][ids] for k in ('history_lo', 'history_hi')})
        result.append(dict(stratum=s, rows=len(ids), keys=len(count), histories=len(set(hs)),
            largest_key_share=float(count.max())/len(ids),
            query_plies={str(int(p)): int((data['query_ply'][ids] == p).sum())
                         for p in data['query_ply'][ids].unique()},
            query_kinds={str(k): int((data['query_kind'][ids] == k).sum()) for k in (0, 1)}))
    return dict(rows=len(data['last']), strata=result)
