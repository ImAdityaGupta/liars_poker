"""CPU-only necessary consistency test for two conditional value heads.

This is a diagnostic, not a projection or a new training objective. Existence
of a bounded joint payoff matrix is necessary but not sufficient for game
realizability. Integer-flow rounding is explicitly bounded.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow
from scripts.pbs55_runtime import game55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs55_weighted_learning import hand_weights


def feasibility(joint, v0, v1, scale=1_000_000_000):
    """P1 winning mass must match both conditional heads and obey blockers."""
    joint = np.asarray(joint, dtype=np.float64)
    joint = joint / joint.sum()
    v0, v1 = np.asarray(v0, dtype=np.float64), np.asarray(v1, dtype=np.float64)
    p0, p1 = joint.sum(1), joint.sum(0)
    rows = p0 * (np.clip(v0, -1, 1) + 1) / 2
    cols = p1 * (1 - np.clip(v1, -1, 1)) / 2
    n, m = joint.shape
    i, j = np.nonzero(joint)
    starts = np.concatenate((np.zeros(n, dtype=int), i + 1, np.arange(m) + 1 + n))
    ends = np.concatenate((np.arange(n) + 1, j + 1 + n, np.full(m, n + m + 1)))
    capacities = np.floor(np.concatenate((rows, joint[i, j], cols)) * scale).astype(np.int64)
    graph = coo_matrix((capacities, (starts, ends)), shape=(n + m + 2, n + m + 2)).tocsr()
    flow = maximum_flow(graph, 0, n + m + 1).flow_value / scale
    deficit = max(rows.sum(), cols.sum()) - flow
    # Each floored edge loses less than 1/scale. This conservative total-edge
    # bound also bounds lost max flow; actual error is normally much smaller.
    rounding_bound = len(capacities) / scale
    return dict(deficit=float(deficit), rounding_bound=rounding_bound,
                certified_deficit=max(0., float(deficit) - rounding_bound),
                head_balance_error=float(abs(p0 @ v0 + p1 @ v1)),
                max_bound_violation=float(max(0., np.abs(v0).max()-1, np.abs(v1).max()-1)))


def self_test():
    diagonal = np.eye(2) / 2
    assert feasibility(diagonal, [1, -1], [-1, 1])['certified_deficit'] == 0
    impossible = feasibility(diagonal, [1, -1], [1, -1])
    assert impossible['head_balance_error'] == 0 and impossible['certified_deficit'] > .499
    rng = np.random.default_rng(412)
    joint = rng.random((9, 7)); joint *= rng.random((9, 7)) > .2; joint /= joint.sum()
    payoff = rng.uniform(-1, 1, joint.shape)
    v0 = (joint * payoff).sum(1) / joint.sum(1)
    v1 = -(joint * payoff).sum(0) / joint.sum(0)
    assert feasibility(joint, v0, v1)['certified_deficit'] == 0


@torch.no_grad()
def main():
    self_test()
    torch.set_num_threads(2)
    started = time.perf_counter()
    state = torch.load('artifacts/pbs_dense_data_20261116/checkpoint.pt', map_location='cpu', weights_only=False)
    data = state['replay']['data']
    d, t, c = game55('cpu')
    net = HalfCallValue(d, t, c).eval()
    old = torch.load('artifacts/pbs_matrix_extension_20261116/model_f0006.pt', map_location='cpu', weights_only=False)
    hist = [int(lo) | (int(hi) << 62) for lo, hi in zip(data['history_lo'], data['history_hi'])]
    plies = torch.tensor([h.bit_count() for h in hist])
    generator = torch.Generator().manual_seed(17513)
    ids = []
    for ply in (4, 6, 8):
        candidates = torch.where(data['validation'] & (plies == ply))[0]
        ids.extend(candidates[torch.randperm(len(candidates), generator=generator)[:24]].tolist())
    ix = torch.tensor(ids)
    features = net.features(data['last'][ix], data['x'][ix], data['y'][ix], data['actor'][ix])
    labels = {name: [data[f'v{s}'][ix].double().numpy() for s in (0, 1)] for name in ('teacher',)}
    half = features[0][:, -2*len(d):]
    labels['half'] = [half[:, s*len(d):(s+1)*len(d)].double().numpy() for s in (0, 1)]
    for name, weights in (('N006', old['model']), ('fit18', state['model'])):
        net.load_state_dict(weights, strict=False)
        labels[name] = [v.double().numpy() for v in net.from_features(*features)]
    rows = []
    weights = [w.double().numpy() for w in hand_weights(d, data['x'][ix], data['y'][ix])]
    for k, original_id in enumerate(ids):
        joint = d.double().numpy() * data['x'][original_id].double().numpy()[:, None] * data['y'][original_id].double().numpy()[None, :]
        for name, values in labels.items():
            result = feasibility(joint, values[0][k], values[1][k])
            alpha = 1.
            if name in ('N006', 'fit18') and result['certified_deficit'] > 1e-5:
                low, high = 0., 1.
                for _ in range(9):
                    mid = (low + high) / 2
                    candidate = [(1-mid)*labels['half'][s][k] + mid*values[s][k] for s in (0, 1)]
                    if feasibility(joint, *candidate)['certified_deficit'] <= 1e-5:
                        low = mid
                    else:
                        high = mid
                alpha = low
            blended = [(1-alpha)*labels['half'][s][k] + alpha*values[s][k] for s in (0, 1)]
            mse = sum(np.sum(weights[s][k]*(values[s][k]-labels['teacher'][s][k])**2) for s in (0, 1))/2
            blend_mse = sum(np.sum(weights[s][k]*(blended[s]-labels['teacher'][s][k])**2) for s in (0, 1))/2
            rows.append(dict(row=original_id, ply=int(plies[original_id]), last=int(data['last'][original_id]),
                             birth=int(data['birth'][original_id]), model=name, alpha=alpha,
                             target_mse=float(mse), restricted_target_mse=float(blend_mse), **result))
    summary = {}
    for name in labels:
        subset = [r for r in rows if r['model'] == name]
        summary[name] = dict(rows=len(subset), violations=sum(r['certified_deficit'] > 1e-5 for r in subset),
                             mean_certified_deficit=float(np.mean([r['certified_deficit'] for r in subset])),
                             max_certified_deficit=max(r['certified_deficit'] for r in subset),
                             max_balance_error=max(r['head_balance_error'] for r in subset),
                             mean_alpha=float(np.mean([r['alpha'] for r in subset])),
                             target_rmse=float(np.sqrt(np.mean([r['target_mse'] for r in subset]))),
                             restricted_target_rmse=float(np.sqrt(np.mean([r['restricted_target_mse'] for r in subset]))))
    result = dict(summary=summary, rows=rows, seconds=time.perf_counter()-started,
                  interpretation='Necessary joint-payoff consistency only; not equilibrium accuracy or legal-policy feasibility. Latest replay, held-out groups, 24 sampled rows at each of plies 4,6,8.')
    path = Path('artifacts/pbs_opening_audit_20261117/joint_value_feasibility.json')
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k != 'rows'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
