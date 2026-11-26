"""Read-only audits of saved openings and estimator behavior in the CALL/M study."""
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'artifacts/pbs_sog_learning_lab_20261121/matrix_structure_20261123'


def main():
    import torch
    torch.set_num_threads(1)
    aa = torch.load(OUT/'greedy_average/opening.pt', map_location='cpu', weights_only=False)
    bb = torch.load(OUT/'greedy_requery/opening.pt', map_location='cpu', weights_only=False)
    parity = []
    for seat, (a, b) in enumerate(zip(aa, bb)):
        assert a.row_table.keys() == b.row_table.keys()
        assert a.summaries.keys() == b.summaries.keys()
        def diff(pairs):
            differences = [float((x-y).abs().max()) for x, y in pairs]
            return dict(max_abs=max(differences, default=0), changed=sum(v>0 for v in differences),
                        compared=len(differences))
        parity.append(dict(seat=seat,
            rows=diff((a.row_table[h], b.row_table[h]) for h in a.row_table),
            own_reaches=diff((a.summaries[h][0], b.summaries[h][0]) for h in a.summaries),
            opponent_bounds=diff((a.summaries[h][1], b.summaries[h][1]) for h in a.summaries)))
    estimators = {}
    for folder in sorted(OUT.iterdir()):
        path = folder/'matches.jsonl'
        if not path.exists():
            continue
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        seats = {}
        for seat in (0, 1):
            rows = [r for r in records if r['seat']==seat]
            if len(rows)<2:
                continue
            measures = {}
            for key in ('score', 'controlled'):
                values = [r[key] for r in rows]
                se = statistics.stdev(values)/len(values)**0.5
                mean = statistics.mean(values)
                measures[key] = dict(n=len(values), win_percent=100*mean,
                    ci95=[100*(mean-1.96*se), 100*(mean+1.96*se)], standard_error=se)
            seats[str(seat)] = measures
        estimators[folder.name] = seats
    result = dict(greedy_opening_comparison=parity, score_estimators=estimators,
        caveat='Both estimates use the same public trajectories. This is a descriptive variance audit; no coefficient or reported estimator was selected after inspecting outcomes.')
    (OUT/'score_audit.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__=='__main__':
    main()
