"""Read saved root timings; does not touch training or use CUDA."""
import json
import time
from pathlib import Path
from itertools import combinations
import numpy as np

root = Path('artifacts/cfr69_two_reply_attack_20261026/M10')
now = time.time()
triples = np.array(list(combinations(range(69), 3)))
rows = []
for path in (root / 'roots').glob('*.npz'):
    with np.load(path) as d:
        rows.append((int(d['index']), float(d['seconds']), path.stat().st_mtime, int(d['active_hands'])))
a = np.array(rows)
out = dict(progress=json.loads((root / 'progress.json').read_text()), saved=len(rows), recent={})
for minutes in (5, 15, 30):
    z = a[a[:, 2] >= now - 60 * minutes]
    out['recent'][minutes] = dict(completed=len(z), roots_per_second=len(z)/(60*minutes), mean_worker_seconds=float(z[:, 1].mean()) if len(z) else None)
out['by_first_claim'] = {}
cs = triples[a[:, 0].astype(int), 0]
for c in np.unique(cs):
    z = a[cs == c]
    out['by_first_claim'][int(c)] = dict(count=len(z), total=int((triples[:, 0] == c).sum()), mean_seconds=float(z[:, 1].mean()), active_hands=float(z[:, 3].mean()))
out['worker_seconds_quantiles'] = np.quantile(a[:, 1], [0, .5, .9, .99, 1]).tolist()
print(json.dumps(out, indent=2))
