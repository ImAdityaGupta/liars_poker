"""Read-only CPU analysis of cached openings and completed score records.

Only decompress the root action rows, never the multi-GB full plan. No solves
or GPU work. Opening probabilities are exact for each saved average policy.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

SPECS = [('C1', 'c1_commit256k', 'opening256k'),
         ('C2', 'c2_uniform4', 'opening4ply'),
         ('C3', 'c3_later64k', 'opening256k'),
         ('C4', 'c4_uniform4_plus1m', 'opening4ply_plus1m'),
         ('C5', 'c5_grow16', 'opening256k_grow16')]
KINDS = ['RankHigh', 'Pair', 'TwoPair', 'Trips', 'FullHouse', 'Quads']
NAMES = ['High card', 'Pair', 'Two pair', 'Trips', 'Full house', 'Quads']


def root_rows(folder):
    import torch
    import zstandard as zstd
    record = json.loads((folder / 'complete.json').read_text())
    path = folder / 'metadata.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record['metadata_sha256']
    meta = torch.load(path, map_location='cpu', weights_only=False)
    node = meta['index'][0]
    assert int(meta['actors'][node]) == 0
    start, degree = int(meta['offsets'][node]), int(meta['degrees'][node])
    columns = meta['columns'][start:start+degree].numpy()
    local = meta['local'][start:start+degree].numpy()
    spec = record['arrays']['p0']
    assert spec['shape'][0] == 1 and degree == 69
    np.testing.assert_array_equal(columns, np.arange(1, 70))
    np.testing.assert_array_equal(np.sort(local), np.arange(69))
    size = 69 * spec['shape'][-1] * np.dtype(spec['dtype']).itemsize
    with (folder / 'p0.zst').open('rb') as f:
        with zstd.ZstdDecompressor().stream_reader(f) as reader:
            raw = bytearray()
            while len(raw) < size:
                chunk = reader.read(size-len(raw))
                if not chunk:
                    raise ValueError('Truncated root policy')
                raw.extend(chunk)
    policy = np.frombuffer(raw, dtype=spec['dtype']).reshape(69, -1)[local].T.astype(float)
    assert np.isfinite(policy).all() and policy.min() >= 0
    np.testing.assert_allclose(policy.sum(1), 1, atol=2e-6)
    return policy, record['metrics']


def summary(values):
    v = np.asarray(values, dtype=float) * 100
    half = 1.96 * v.std(ddof=1) / math.sqrt(len(v))
    return dict(n=len(v), mean=float(v.mean()), half=float(half),
                ci=[float(v.mean()-half), float(v.mean()+half)])


def aggregate(records, limit=None):
    result = {f'P{s+1}': summary([r['controlled'] for r in records[s]][:limit]) for s in (0, 1)}
    a, b = result['P1'], result['P2']
    gap = 100-a['mean']-b['mean']; half = math.hypot(a['half'], b['half'])
    result.update(gap=gap, gap_ci=[gap-half, gap+half],
                  seconds=sum(r['seconds'] for seat in records for r in seat[:limit]))
    return result


def collect(folder, out):
    import torch
    from scripts.pbs55_runtime import SPEC
    from liars_poker.core import possible_starting_hands
    from liars_poker.env import rules_for_spec
    torch.set_num_threads(1)
    hands = possible_starting_hands(SPEC)
    weights = np.array([math.prod(math.comb(4, n) for n in Counter(h).values()) / math.comb(24, 5) for h in hands])
    assert abs(weights.sum()-1) < 1e-12
    rules = rules_for_spec(SPEC)
    groups = np.array([KINDS.index(kind) for kind, _ in rules.claims])
    labels = []
    for i, (kind, _) in enumerate(rules.claims):
        req = list(rules.claim_requirements(i))
        labels.append(f'{req[0][0]} high' if kind == 'RankHigh' else ''.join(str(rank)*n for rank, n in req))
    result = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), category_names=NAMES,
                  claim_labels=labels, openings={}, history={}, scores={}, common={}, pairs={}, tv={})
    policies = {}; cache = {}; records = {}
    for tag, name, opening in SPECS:
        if opening not in cache:
            cache[opening] = root_rows(folder / 'openings' / opening)
        p, metrics = cache[opening]; policies[tag] = p
        marginal = weights @ p
        cats = [float(marginal[groups == i].sum()*100) for i in range(6)]
        entropy = float(weights @ (-(p*np.log2(np.maximum(p, 1e-300))).sum(1)))
        result['openings'][tag] = dict(categories=cats, claims=(marginal*100).tolist(),
            entropy_bits=entropy, mean_claim=float(marginal @ np.arange(1, 70)), metrics=metrics,
            top_claims=[dict(claim=labels[i],percent=float(marginal[i]*100)) for i in np.argsort(-marginal)[:8]],
            hands={''.join(map(str,hands[i])):dict(categories=[float(p[i,groups==g].sum()*100) for g in range(6)],
                top_claims=[dict(claim=labels[j],percent=float(p[i,j]*100)) for j in np.argsort(-p[i])[:4]])
                for i in range(len(hands))})
        seats = []
        for s in (0, 1):
            rs = [json.loads(f.read_text()) for f in sorted((folder/name/'records').glob(f'p{s+1}_*.json'))]
            assert [r['index'] for r in rs] == list(range(len(rs)))
            seats.append(rs)
        records[tag] = seats
        result['scores'][tag] = aggregate(seats)
    n = min(len(s) for seats in records.values() for s in seats)
    result['common_n'] = n
    for tag in records:
        result['common'][tag] = aggregate(records[tag], n)
        result['tv'][tag] = {other:float(weights @ (np.abs(policies[tag]-p).sum(1)/2)*100) for other,p in policies.items()}
    for a, b in [('C2','C1'), ('C4','C2'), ('C3','C1'), ('C5','C1')]:
        diff = {}
        for s in (0,1):
            aa,bb = records[a][s][:n],records[b][s][:n]
            assert all(x['seed']==y['seed'] for x,y in zip(aa,bb))
            diff[f'P{s+1}'] = summary([x['controlled']-y['controlled'] for x,y in zip(aa,bb)])
        gain = diff['P1']['mean']+diff['P2']['mean']
        half = math.hypot(diff['P1']['half'],diff['P2']['half'])
        diff.update(gap_reduction=gain, ci=[gain-half,gain+half])
        result['pairs'][a+' minus '+b] = diff
    np.testing.assert_array_equal(policies['C1'], policies['C3'])
    for name in ('projected4k','projected64k','projected256k','full4_probe'):
        path = folder.parent/'opening_idea_study_20261122'/name/'opening_summary.json'
        if path.exists():
            old = json.loads(path.read_text()); m = np.array(old['opening_probabilities'])[1:]
            result['history'][name] = dict(categories=[float(m[groups==i].sum()*100) for i in range(6)],
                claims=(m*100).tolist(), edges=old['edges'], updates=old['updates'])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(out)
    np.savez_compressed(out.with_suffix('.npz'), weights=weights, **policies)
    print(json.dumps({k:v for k,v in result.items() if k in ('utc','scores','common','pairs','tv','history')}))
    print(json.dumps({k:{kk:vv for kk,vv in v.items() if kk not in ('hands','claims','metrics')} for k,v in result['openings'].items()}))


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();collect(args.root,args.out)
