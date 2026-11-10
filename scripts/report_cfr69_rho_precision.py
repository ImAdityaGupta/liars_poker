"""Save the small dashboard evidence and refresh the precision experiment report."""
import json
from pathlib import Path
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[1]
with urlopen('http://localhost:18801/api/state',timeout=30) as response:
    state=json.load(response)
data=state['precision']
(ROOT/'docs/data/rho_tensor_precision_20261028.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
def score(m):
    return f"{100*m['p2_win']:.4f}% [{100*m['p2_win_ci95'][0]:.4f}, {100*m['p2_win_ci95'][1]:.4f}]"
complete=[m for m in data['metrics'] if m['status']=='complete']
lines=['## Results','',f"Queue state at this refresh: **{data['status']['status']}**; {len(complete)} completed evaluations.",
       'Only completed scores appear below. All scores are P2 wins; higher is better.','',
       '| Policy | Attacker | Games | P2 win rate [95% sampling CI] |',
       '| --- | --- | ---: | --- |']
for m in complete:
    attacker='Saved optimized early + own D1' if m['job']['mode']=='optimized' else 'Direct own D1'
    lines.append(f"| {m['job']['tag']} | {attacker} | {m['games']:,} | {score(m)} |")
lines+=['','[Saved numerical evidence](../../data/rho_tensor_precision_20261028.json).',
        'The original rho07 optimized score and reconstructed extended-rho07 direct-D1 scores are different diagnostics.',
        'Sampling intervals are conditional on the frozen policies and attackers.','']
report=ROOT/'docs/experiments/69_claim/2026-10-28_20-56-38_69_claim_rho_tensor_precision.md'
text=report.read_text(encoding='utf-8').split('## Results')[0]+'\n'.join(lines)
report.write_text(text,encoding='utf-8')
print(json.dumps(dict(status=data['status'],completed=len(complete),active_games=data['active'].get('games')),indent=2))
