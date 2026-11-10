"""Select range scoring for remaining fixed-opponent jobs only after full pilot.

Called after benchmark exits; failure leaves the original binary path enabled.
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json


def main(folder='artifacts/pbs30_20261104/main'):
    folder = Path(folder)
    path = folder/'range_eval/summary.json'
    data = json.loads(path.read_text())
    runs = [r for r in data['results'] if r['method']=='range' and r['opponent'].startswith('path:') and r['complete']]
    if data['kind']!='complete' or len(runs)<3:
        raise RuntimeError('Range benchmark not complete; retain binary evaluation')
    for run in runs:
        if any(s['variance'] is None or s['variance']<0 or not 0<=s['win_percent']<=100 for s in run['seats']):
            raise RuntimeError('Invalid range score; retain binary evaluation')
    atomic_json(folder/'RANGE_SCORING_VALIDATED.json', dict(
        method='exact joint-hand integration along public trajectories',
        evidence=str(path), selected_batch=data['selected_batch'],
        scope='remaining fixed-opponent precision jobs; original counts retained'))
    print('Validated range scoring enabled for remaining fixed-opponent precision jobs', flush=True)


if __name__=='__main__':
    main()
