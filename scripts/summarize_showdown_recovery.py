"""Save the collected recovery evidence and print completed evaluation summaries."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
data={role:json.loads((ROOT/f'artifacts/recovery_20261102_{role}.json').read_text(encoding='utf-8-sig')) for role in ('55','45','meta')}
(ROOT/'docs/data/showdown_recovery_20261102.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
for role in ('55','45'):
    for game,info in data[role]['games'].items():
        r=[r for r in info['latest'] if r.get('games_per_seat',0)>=1048576][-1]
        p1,p2=1-r['p_second'],1-r['p_first'];c1,c2=r['seat_ci95'][1],r['seat_ci95'][0]
        print(f"{game}@{r['iteration']}: P1 {p1*100:.4f}% [{100*(1-c1[1]):.4f}, {100*(1-c1[0]):.4f}], P2 {p2*100:.4f}% [{100*(1-c2[1]):.4f}, {100*(1-c2[0]):.4f}], gap {r['exploitability_estimate']*100:.3f}% [{r['low']*100:.3f}, {r['high']*100:.3f}]")
for r in data['meta']['long_scores']:
    if r['name'].endswith('own_d1'):
        print(f"{r['name']}: {100*r['win_rate']:.4f}% [{100*r['low']:.4f}, {100*r['high']:.4f}]")
