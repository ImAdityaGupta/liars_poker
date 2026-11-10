"""Read-only recent completed scores and queue state for scheduling discussion."""
import argparse
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from liars_poker.eval.neural_run_monitor import evaluation_rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    queue=json.loads((a.root/'active_allocations.json').read_text())
    result=dict(rotation=json.loads((a.root/'rotation.json').read_text()),
                free_gib=shutil.disk_usage(a.root).free/2**30,games={})
    for name in queue['allocations']:
        run=a.root/name
        rows=[r for r in evaluation_rows(run) if r.get('games_per_seat',0)>=1048576]
        result['games'][name]=[dict(iteration=r['iteration'],games=r['games_per_seat'],
            gap_pct=100*r['exploitability_estimate'],ci_pct=[100*r['low'],100*r['high']],
            p1_pct=100*r['target_p1_win'],p2_pct=100*r['target_p2_win']) for r in rows[-5:]]
    print(json.dumps(result,indent=2))
