"""Read-only CPU audit of the richer-teacher fitting change.

No training, CUDA work, or mutation of production artifacts. Compare saved
models on identical held-out inputs; separate changing data from model changes.
"""
import collections
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs18_core import normalize
from scripts.pbs_sog_learning_lab import split
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue

LAB = ROOT / 'artifacts/pbs_sog_learning_lab_20261121'
NEW = LAB / 'matrix_cycles_richer_20261122'
OUT = LAB / 'matrix_fit_review_20261122'


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def events(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def cache(rows, d):
    x, y = (torch.stack([r[k] for r in rows]) for k in ('x', 'y'))
    masses = torch.cat((y @ d.T, x @ d), 1)
    own = torch.cat((x, y), 1)
    posterior = torch.cat((normalize(x*masses[:, :len(d)]),
                           normalize(y*masses[:, len(d):])), 1)/2
    return dict(x=x, y=y, masses=masses, own=own, posterior=posterior,
                target=torch.stack([torch.cat((r['v0'], r['v1'])) for r in rows]),
                last=torch.tensor([r['last'] for r in rows]),
                actor=torch.tensor([r['actor'] for r in rows]), rows=rows)


def aggregate(values, indices=None):
    if indices is not None:
        values = {k: v[indices] for k, v in values.items()}
    out = {'n': len(values['posterior_mse'])}
    for k, v in values.items():
        if k.endswith('_mse'):
            out[k.removesuffix('_mse')+'_rmse'] = float(v.mean().sqrt())
        else:
            out[k] = float(v.mean())
    return out


@torch.no_grad()
def assess(net, data):
    values = collections.defaultdict(list)
    for begin in range(0, len(data['rows']), 32):
        z = {k: v[begin:begin+32] for k, v in data.items() if k != 'rows'}
        bound = net.predict(z['last'], z['x'], z['y'], z['actor'])
        raw = net.predict(z['last'], z['x'], z['y'], z['actor'], bounded=False)
        err, rawerr = (p.sub(z['target']).square() for p in (bound, raw))
        weights = .5/err.shape[1] + .5*z['posterior']
        ownzero = z['own'] == 0
        for k, v in dict(
            posterior_mse=(err*z['posterior']).sum(1),
            uniform_mse=err.mean(1),
            mixed_mse=(err*weights).sum(1),
            raw_posterior_mse=(rawerr*z['posterior']).sum(1),
            raw_mixed_mse=(rawerr*weights).sum(1),
            deployed_vs_raw_mse=((bound-raw).square()*z['posterior']).sum(1),
            raw_huber=(torch.nn.functional.smooth_l1_loss(raw, z['target'], reduction='none')*weights).sum(1),
            bounded_huber=(torch.nn.functional.smooth_l1_loss(bound, z['target'], reduction='none')*weights).sum(1),
            uniform_zero_contribution=(err*ownzero).mean(1),
            unsupported_fraction=ownzero.float().mean(1),
            impossible_conditional_fraction=(z['masses']==0).float().mean(1),
            zero_joint_fraction=(z['posterior'].sum(1)==0).float(),
            zero_sum_abs=(bound*z['posterior']).sum(1).abs(),
        ).items():
            values[k].append(v)
    values = {k: torch.cat(v) for k, v in values.items()}
    out = aggregate(values)
    groups = collections.defaultdict(list)
    for i, row in enumerate(data['rows']):
        for name in (f'actor{row["actor"]}', f'ply{row["ply"]}',
                     f'claim_bin{row["last"]//12}', 'origin_'+row.get('label_origin', 'initial'),
                     'source_'+row.get('source', 'unknown')):
            groups[name].append(i)
    out['groups'] = {k: aggregate(values, v) for k, v in groups.items()}
    return out


@torch.no_grad()
def target_changes(previous, labels, d):
    pairs = [(previous[r['key']], r) for r in labels if r['key'] in previous]
    data = cache([b for a, b in pairs], d)
    oldtarget = torch.stack([torch.cat((r['v0'], r['v1'])) for r, _ in pairs])
    diff = data['target']-oldtarget
    zero = data['own'] == 0
    return dict(n=len(pairs),
        posterior_rmse=float((diff.square()*data['posterior']).sum(1).mean().sqrt()),
        uniform_rmse=float(diff.square().mean().sqrt()),
        zero_own_uniform_rmse=float(diff[zero].square().mean().sqrt()),
        positive_own_uniform_rmse=float(diff[~zero].square().mean().sqrt()),
        prior_generation=dict(collections.Counter(a.get('generation', -1) for a, _ in pairs)))


@torch.no_grad()
def main():
    start = time.perf_counter()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    d, t, _ = game55('cpu')
    oldstate = load(LAB/'matrix_cycles_repeat/checkpoint.pt')
    assert oldstate['cycle'] == 16
    net = ChoiceMatrixValue(d, t)
    original = load(LAB/'labels.pt')[:1024]
    valid = lambda rows: [r for r in rows if split(r) == 0]
    datasets = {'original_fixed': cache(valid(original), d)}
    replay = {r['key']: r for r in oldstate['replay']}
    result = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  device='cpu', models={}, target_changes={}, composition={}, fits={})
    for cycle in range(17, 21):
        labels = load(NEW/f'labels_{cycle:02d}.pt')
        result['target_changes'][cycle+1] = target_changes(replay, labels, d)
        result['composition'][cycle+1] = dict(n=len(labels), valid=len(valid(labels)),
            claims=dict(collections.Counter(r['last']//12 for r in valid(labels))),
            actors=dict(collections.Counter(r['actor'] for r in valid(labels))),
            plies=dict(collections.Counter(r['ply'] for r in valid(labels))))
        datasets[f'cycle{cycle+1}_heldout'] = cache(valid(labels), d)
        replay.update({r['key']: r for r in labels})
    result['replay'] = dict(n=len(replay),
        old_target_fraction=sum(not r.get('relative_frontier_average', False) for r in replay.values())/len(replay),
        generation=dict(collections.Counter(r.get('generation', -1) for r in replay.values())),
        unique_keys=len(replay),
        train_histories=len({r['history'] for r in replay.values() if split(r) != 0}),
        valid_histories=len({r['history'] for r in replay.values() if split(r) == 0}))
    for cycle in range(16, 21):
        path = LAB/'matrix_cycles_repeat/policy_16.pt' if cycle == 16 else NEW/f'policy_{cycle:02d}.pt'
        state = load(path)
        net.correction.copy_(state['model']['correction']); net.prepare()
        payoff = net.call_utility+net.correction
        feasible = d[None].expand_as(payoff) > 0
        record = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            finite=bool(torch.isfinite(payoff).all()),
            payoff_outside_bounds_fraction=float(((payoff.abs()>1+1e-6)&feasible).sum()/feasible.sum()),
            payoff_min=float(payoff[feasible].min()), payoff_max=float(payoff[feasible].max()),
            datasets={})
        for name, data in datasets.items():
            record['datasets'][name] = assess(net, data)
        result['models'][cycle+1] = record
        print(json.dumps({'model_cycle': cycle+1, 'metrics': {
            name: {k: v[k] for k in ('n','posterior_rmse','mixed_rmse','raw_posterior_rmse','deployed_vs_raw_rmse')}
            for name,v in record['datasets'].items()}, 'seconds': time.perf_counter()-start}), flush=True)
    for ev in events(NEW/'events.jsonl'):
        if ev['stage'] == 'fit':
            result['fits'].setdefault(ev['cycle']+1, []).append(ev)
    result['seconds'] = time.perf_counter()-start
    (OUT/'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({'complete': True, 'seconds': result['seconds'],
                      'replay': result['replay'], 'target_changes': result['target_changes']}), flush=True)


if __name__ == '__main__':
    main()
