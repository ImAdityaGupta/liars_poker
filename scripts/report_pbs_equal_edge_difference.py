"""Compare own-D1 scores using existing trajectories with matching seeds."""
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.control_pbs_leaf_study import atomic, utc

LAB = ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT = LAB/'equal_edge_allocation_20261124'


def summarize():
    c2 = LAB/'five_search_20261124/c2_uniform4'
    adaptive = OUT/'adaptive_equal_c2'
    seats = {}
    for seat in (1, 2):
        differences = []
        for path in sorted((c2/'records').glob(f'p{seat}_*.json')):
            other = adaptive/'records'/path.name
            if not other.exists():
                continue
            a, b = json.loads(other.read_text()), json.loads(path.read_text())
            assert a['seed'] == b['seed'] and a['index'] == b['index']
            differences.append(100*(a['controlled']-b['controlled']))
        if len(differences) < 2:
            return None
        mean = statistics.mean(differences)
        variance = statistics.variance(differences)/len(differences)
        half = 1.96*math.sqrt(variance)
        seats[f'P{seat}'] = dict(n=len(differences), adaptive_minus_c2_win_pp=mean,
            ci95=[mean-half, mean+half], variance_of_mean=variance)
    gap = -sum(x['adaptive_minus_c2_win_pp'] for x in seats.values())
    half = 1.96*math.sqrt(sum(x['variance_of_mean'] for x in seats.values()))
    row = dict(utc=utc(), seats=seats, adaptive_minus_c2_gap_pp=gap,
        gap_difference_ci95=[gap-half, gap+half],
        note='Paired common-seed own-D1 score differences; each policy faces its own attacker, not a head-to-head match.')
    atomic(OUT/'paired_c2_difference.json', row)
    return row


if __name__ == '__main__':
    print(json.dumps(summarize()))
