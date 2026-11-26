"""Read-only precision/cost audit of saved large-opening scores; no GPU imports."""
import json
import math
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/pbs_sog_learning_lab_20261121/large_opening_20261125'


def var(x):
    return st.variance(x)


def audit():
    rows = []
    for updates in (4096, 8192):
        for prefix in (0, 1, 2):
            for seat in (1, 2):
                records = [json.loads(p.read_text()) for p in sorted(
                    (OUT/f'eval_{updates}/n{prefix}/records').glob(f'p{seat}_*.json'))]
                raw = [r['score'] for r in records]
                scored = [r['controlled'] for r in records]
                control = [b-a for a,b in zip(raw, scored)]
                cov = sum((a-st.mean(raw))*(b-st.mean(control)) for a,b in zip(raw,control))/(len(raw)-1)
                coefficient = -cov/var(control)
                best_variance = max(0., var(raw)-cov*cov/var(control))
                half = 196*math.sqrt(var(scored)/len(scored))
                recent = records[-64:]
                rows.append(dict(updates=updates,prefix=prefix,seat=seat,n=len(records),half_pp=half,
                    raw_to_control_variance_ratio=var(raw)/var(scored),
                    descriptive_optimal_coefficient=coefficient,
                    descriptive_max_coefficient_variance_gain=var(scored)/best_variance,
                    n_for_half_pp_05=math.ceil(len(records)*(half/.5)**2),
                    last64_seconds_per_game=st.mean(r['seconds'] for r in recent),
                    last64_control_seconds=st.mean(r['control_seconds'] for r in recent),
                    last64_new_solves=sum(r['new_solves'] for r in recent),
                    outside_opening_fraction=st.mean(r.get('outside_opening',False) for r in records)))
    print(json.dumps(dict(note='Coefficient fit is descriptive only, not a new valid CI or published estimator.',rows=rows),indent=2))


if __name__ == '__main__':
    audit()
