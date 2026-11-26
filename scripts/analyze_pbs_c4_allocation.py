"""CPU-only accounting of C4's saved expansion topology; no policy changes."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.pbs55_runtime import SPEC
from liars_poker.env import rules_for_spec

torch.set_num_threads(1)
folder = ROOT/'artifacts/pbs_sog_learning_lab_20261121/five_search_20261124/openings/opening4ply_plus1m'
record = json.loads((folder/'complete.json').read_text())
assert hashlib.sha256((folder/'metadata.pt').read_bytes()).hexdigest() == record['metadata_sha256']
meta = torch.load(folder/'metadata.pt', map_location='cpu', weights_only=False)
degrees = meta['degrees'].numpy()
rules = rules_for_spec(SPEC)
labels = []
for i, (kind, _) in enumerate(rules.claims):
    req = list(rules.claim_requirements(i))
    labels.append(f'{req[0][0]} high' if kind == 'RankHigh' else f'{kind} ' + '/'.join(f'{n}x{rank}' for rank,n in req))

selected = []
for mask, node in meta['index'].items():
    depth, remaining = mask.bit_count(), meta['k']-mask.bit_length()
    if depth >= 4 and depth % 2 == 0 and degrees[node] > 0 and remaining > 0:
        claims = [i for i in range(mask.bit_length()) if mask >> i & 1]
        selected.append(dict(history=str(mask), depth=depth, remaining=remaining,
            cost=remaining*(remaining+5)//2, first=claims[0], last=claims[-1],
            claims=[labels[i] for i in claims]))

total = sum(x['cost'] for x in selected)
assert total == meta['metrics']['added_edges'], (total, meta['metrics']['added_edges'])

def group(key):
    groups = defaultdict(lambda: dict(positions=0, edges=0))
    for x in selected:
        r = groups[str(key(x))]
        r['positions'] += 1
        r['edges'] += x['cost']
    return [dict(group=k, **v, edge_percent=100*v['edges']/total) for k,v in sorted(groups.items())]

costs = np.array([x['cost'] for x in selected])
out = dict(utc=datetime.now(timezone.utc).isoformat(), nodes=meta['metrics']['nodes'],
    total_edges=meta['metrics']['edges'], added_edges=total, expanded_positions=len(selected),
    growth_stages=meta['metrics']['stages'],
    by_frontier_ply=group(lambda x:x['depth']),
    by_opening_category=group(lambda x:rules.claims[x['first']][0]),
    by_opening_claim=group(lambda x:labels[x['first']]),
    by_last_category=group(lambda x:rules.claims[x['last']][0]),
    cost_quantiles=dict(zip(('min','p10','p25','median','p75','p90','max'),
        np.quantile(costs,[0,.1,.25,.5,.75,.9,1]).tolist())),
    top_expensive=sorted(selected,key=lambda x:-x['cost'])[:8])
dest=ROOT/'artifacts/pbs_c4_allocation_20261124.json'
dest.write_text(json.dumps(out,indent=2))
print(json.dumps(out))
