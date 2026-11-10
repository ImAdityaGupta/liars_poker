"""Refresh only the neural allocation rows from a saved dashboard export."""
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'docs/data/showdown_rank6_rotation_progress_20261028.json'
data=json.loads(source.read_text(encoding='utf-8-sig'))
path=ROOT/'docs/explainers/showdown_rank6_progress.md'
text=path.read_text(encoding='utf-8')
def score(value,ci):
    return f'{100*value:.4f}% [{100*ci[0]:.4f}, {100*ci[1]:.4f}]'
for row in data['rows']:
    first,second=row['game'].split('v');r=row['latest']
    if not r:continue
    state=data.get('dispositions', {}).get(row['game']) or ('Paused' if row['game']=='2v2' or data.get('rotation_paused') else 'Rotating')
    status=f'{state}; scored O4 at {r["iteration"]:,}'
    replacement=f'| {first} | {second} | {status} | '+score(r['target_p1_win'],r['target_p1_ci95'])+' | '+score(r['target_p2_win'],r['target_p2_ci95'])+f' | {100*r["exploitability_estimate"]:.3f}% [{100*r["low"]:.3f}%, {100*r["high"]:.3f}%] |'
    text=re.sub(rf'^\| {first} \| {second} \|.*$',lambda _:replacement,text,flags=re.M)
text=text.replace('**2 of 16 allocations have evaluated policies; five more are entering the rotating queue.**',
                  '**7 of 16 allocations have evaluated policies; five are in the rotating neural queue.**')
marker='## Coverage\n'
note=('\nLatest neural score refresh: **'+data['retrieved_utc']+'**. '
      'Rows use the latest publication with **at least 1,048,576 games/seat** (3v2 now has 4,194,304), not a partially scored publication or a cherry-picked minimum. '
      '[Saved score extract](../data/showdown_rank6_rotation_progress_20261028.json).\n')
text=re.sub(r'\nLatest neural score refresh:.*?\n', '\n', text)
text=text.replace(marker,marker+note)
text=text.replace('2v2 uses each seat\'s own tensor D1 attacker, 1,048,576 games/seat. Its gap CI',
                  'The six neural rows use each seat\'s own tensor D1 attacker, 1,048,576 games/seat. Each gap CI')
path.write_text(text,encoding='utf-8')
