"""Read-only compact history of completed publications for one game."""
import argparse
import json
from pathlib import Path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    summary=json.loads((a.run/'summary.json').read_text())
    rows=[]
    for path in (a.run/'sampled_evaluation').glob('*/summary.json'):
        r=json.loads(path.read_text())
        if r.get('games_per_seat',0)<1048576:continue
        rows.append(dict(iteration=r['iteration'],training_min=round(r['training_min'],2),
            gap=round(100*r['exploitability_estimate'],6),
            low=round(100*r['low'],6),high=round(100*r['high'],6),
            p1=round(100*(1-r['p_second']),6),p2=round(100*(1-r['p_first']),6),
            sampled_edges=r.get('cumulative_sampled_claim_edges')))
    rows.sort(key=lambda r:r['iteration'])
    chosen=[r for r in rows[:-12] if r['iteration'] in (10000,15000,18000,20000,22500,25000)] + rows[-12:]
    print(json.dumps(dict(current_iteration=summary['iteration'],updated_utc=summary.get('updated_utc'),
        measured_training_h=round(summary['measured_training_s']/3600,3),
        o4_h=round(summary.get('o4_wall_s',0)/3600,3),
        limits=summary.get('edge_controller',{}).get('limits'),scores=chosen),indent=2))
