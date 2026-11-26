"""Read existing attacker results and label diagnostics; no GPU work or mutations."""
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
FIVE = ROOT / 'artifacts/pbs_sog_learning_lab_20261121/five_search_20261124'
OUT = FIVE / 'continuation_attack'
torch.set_num_threads(1)
print(json.dumps({'utc': datetime.now(timezone.utc).isoformat()}))
for tag, name in (('C4', 'c4_uniform4_plus1m'), ('C2', 'c2_uniform4')):
    p = FIVE / name / 'result.json'
    if p.exists():
        old = json.loads(p.read_text())
        print(json.dumps({'ordinary_d1': tag, **{k: old.get(k) for k in ('scores', 'gap', 'gap_ci', 'utc')}}))
for panel in ('C4_p1', 'C4_p2', 'C2_p1', 'C2_p2'):
    folder = OUT / panel
    r = {'panel': panel}
    for name in ('result', 'freeze', 'status'):
        p = folder / (name + '.json')
        if p.exists():
            value = json.loads(p.read_text())
            r[name] = {k: v for k, v in value.items() if k not in ('curve', 'attacker_sha256')}
    events = []
    log = OUT / (panel + '.log')
    if log.exists():
        for line in log.read_text().splitlines():
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if item.get('stage') == 'opening_optimized':
                events.append(item)
    r['construction_predictions'] = events
    measured, clipped, errors = set(), [], []
    for p in (folder / 'leaves').glob('*.pt'):
        x = torch.load(p, map_location='cpu', weights_only=False)
        measured.add(int(x['history']))
        m, samples = x['marginal'].double(), x['samples'].double()
        raw = samples.mean(0) / m.clamp_min(1e-300)
        clipped.append(float((m * ((raw < 0) | (raw > 1))).sum()))
        errors.append(float((samples.std(0) / len(samples)**.5).sum()))
    records = [json.loads(p.read_text()) for p in sorted((folder/'records').glob('*.json'))]
    r['measured_frontiers'] = len(measured)
    r['scoring_handoffs_measured_count'] = sum(int(x['history']) in measured for x in records)
    r['scoring_handoffs_total'] = len(records)
    r['mean_label_clipped_hand_mass'] = float(np.mean(clipped)) if clipped else None
    r['mean_label_marginal_weighted_se'] = float(np.mean(errors)) if errors else None
    print(json.dumps(r))
