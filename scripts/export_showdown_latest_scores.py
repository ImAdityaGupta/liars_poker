"""Read-only export of complete publications for the Showdown tracker."""
import argparse
import json
from pathlib import Path
import sys
from datetime import datetime,timezone
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from liars_poker.eval.neural_run_monitor import evaluation_rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=dict(retrieved_utc=datetime.now(timezone.utc).isoformat(),rows=[])
    for run in sorted(a.root.iterdir()):
        if not run.is_dir() or not (run/'manifest.json').exists():continue
        rows=[r for r in evaluation_rows(run) if r.get('games_per_seat',0)>=1048576]
        if rows:result['rows'].append(dict(game=run.name,latest=max(rows,key=lambda r:r['iteration'])))
    a.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(output=str(a.output),games=[r['game'] for r in result['rows']])))
