"""Check hashes, decision-group completeness, posterior weights, and labels."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy


def digest(path: Path) -> str:
    h = sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory', type=Path)
    ap.add_argument('--blueprint', type=Path)
    args = ap.parse_args()
    manifest = json.loads((args.directory/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['version'] == 2
    for name, expected in manifest['file_sha256'].items():
        assert digest(args.directory/name) == expected, name
    s = np.load(args.directory/'states.npz')
    n = manifest['counts']['total']
    h0, h1, claims, source, gid, weight = (s[name] for name in
        ('h0', 'h1', 'claims', 'source', 'group_id', 'conditional_weight'))
    assert len(h0) == len(h1) == len(claims) == len(source) == len(gid) == len(weight) == n
    assert np.all(claims[:, 0] < claims[:, 1]) and np.all(claims[:, 1] < claims[:, 2])
    assert np.all(claims[:, 2] < 69)
    assert np.array_equal(np.bincount(source.astype(int), minlength=4), [
        manifest['counts']['on_policy'], manifest['counts']['p1_group_leaves'],
        manifest['counts']['p2_group_leaves'], manifest['counts']['coverage']])
    assert np.all(gid[(source == 0) | (source == 3)] == -1)
    assert np.all((weight[source == 1] > 0) & (weight[source == 1] <= 1))
    assert np.all((weight[source == 2] > 0) & (weight[source == 2] <= 1))
    for code, meta_name in ((1, 'p1_group_meta'), (2, 'p2_group_meta')):
        meta = s[meta_name]
        assert len(meta) == manifest['counts'][f'p{code}_groups']
        indices = np.flatnonzero(source == code)
        group_ids = gid[indices]
        bounds = np.searchsorted(group_ids, np.arange(len(meta)+1))
        assert bounds[0] == 0 and bounds[-1] == len(indices)
        for group in range(len(meta)):
            ix = indices[bounds[group]:bounds[group+1]]
            assert len(ix) > 0 and np.all(gid[ix] == group)
            if code == 1:
                c, r, hand, reach = meta[group]
                assert reach > 0
                assert np.all(claims[ix, 0] == c) and np.all(claims[ix, 1] == r)
                assert np.all(h0[ix] == hand)
                actions = np.arange(int(r)+1, 69)
                for other in np.unique(h1[ix]):
                    sub = ix[h1[ix] == other]
                    assert np.array_equal(claims[sub, 2], actions)
                for action in actions:
                    sub = ix[claims[ix, 2] == action]
                    assert abs(float(weight[sub].sum()) - 1) < 2e-5
            else:
                c, r, a, hand, reach = meta[group]
                assert reach > 0
                assert np.all(claims[ix] == [c, r, a]) and np.all(h1[ix] == hand)
                assert len(np.unique(h0[ix])) == len(ix)
                assert abs(float(weight[ix].sum()) - 1) < 2e-5
    labels = [np.load(args.directory/f'labels_{stream}.npy') for stream in (0, 1)]
    for arr in labels:
        assert arr.shape == (n, 2) and np.isfinite(arr).all()
        assert np.max(np.abs(arr)) <= 1.00001
    call, term = s['call_probability'], s['exact_call_term']
    assert call.shape == term.shape == (n, 2)
    assert np.all((call >= 0) & (call <= 1))
    assert np.allclose(term, call * np.where(s['latest_truth'][:, None], 1, -1))
    if args.blueprint is not None:
        policy, _ = load_policy(str(args.blueprint))
        truth_table = np.stack(BatchedLimitedBestResponse(policy, depth=1).truth)
        expected_truth = truth_table[claims[:, 2], h0, h1]
        assert np.array_equal(s['latest_truth'], expected_truth)
    for path, expected in manifest['policy_sha256'].items():
        candidate = ROOT/path
        if candidate.exists():
            assert digest(candidate) == expected, path
    # The final claim forces the P2 call under both frozen policies.
    last = claims[:, 2] == 68
    assert np.allclose(call[last], 1, atol=1e-5)
    assert np.allclose(labels[0][last], term[last], atol=1e-5)
    assert np.allclose(labels[1][last], term[last], atol=1e-5)
    report = {'states': n, 'counts': manifest['counts'],
              'independent_stream_rmse': np.sqrt(np.mean((labels[0]-labels[1])**2,
                                                        axis=0)).tolist(),
              'family_counts_on_policy': np.bincount(np.digitize(
                  claims[source == 0, 2], [12, 27, 33, 63]), minlength=5).tolist()}
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
