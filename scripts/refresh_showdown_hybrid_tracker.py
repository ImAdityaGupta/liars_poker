"""Refresh the tracker from saved complete hybrid evaluations, preserving 4v4 evidence."""
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'docs/explainers/showdown_rank6_progress.md'
text=path.read_text(encoding='utf-8')
rows={}
for filename in ('showdown_rotation_scores_20261029.json','showdown_hybrid34_scores_20261029.json'):
    data=json.loads((ROOT/'docs/data'/filename).read_text())
    rows.update({r['game']:r['latest'] for r in data['rows']})

def score(value,ci):return f'{100*value:.4f}% [{100*ci[0]:.4f}, {100*ci[1]:.4f}]'

text=text.replace('**7 of 16 allocations have evaluated policies.**','**9 of 16 allocations have evaluated policies.**')
begin=text.index('## Coverage\n')
end=text.index('| P1 cards |',begin)
text=text[:begin]+'''## Coverage

**29 October refresh:** the table now includes the latest completed hybrid
publications for 2v3, 2v4, 4v2, 3v3, 3v4 and 4v3. These replace the older
neural baselines in the main table; selection is by latest completed publication,
not by lowest observed gap. The saved exports retain neural baselines too:
[Showdown scores](../data/showdown_rotation_scores_20261029.json),
[3v4/4v3 scores](../data/showdown_hybrid34_scores_20261029.json).

**Current schedule:** all five active hybrids use **8M intended edges/update**,
with O4 refitting and 1,048,576-game/seat evaluation every **500 updates**
(roughly4B intended edges). Both queues rotate in60-minute visits and retune
traversal/inference batching after budget increases. 2v3-hybrid is parked at15k;
3v2 is done for this phase. Historical neural runs remain parked.

- [2v4 / 4v2 / 3v3 hybrid rotation](../experiments/showdown_rank6/2026-10-29_05-13-16_four_hybrid_rotation.md), [dashboard18804](http://localhost:18804).
- [3v4 / 4v3 hybrid rotation](../experiments/showdown_rank6/2026-10-29_04-05-34_3v4_4v3_hybrid_rotation.md), [dashboard18805](http://localhost:18805).

Win rates are the named player's wins against its own restricted attacker,
not head-to-head wins between the listed policies. Higher is better.
**Gap = 1 − (P1 win rate + P2 win rate)**, displayed as a percentage.
With exact best responses this would be exploitability in our convention;
these approximate attacks can miss exploits, even when the measured gap is zero.

**The rows do not all use equally strong evaluation.** In particular, 4v4 uses
optimized early play + own frozen D1, whereas the other allocations use direct
D1. Its larger gap is therefore not evidence that it has a worse policy.
Treat this as a coverage tracker, not a cross-game strength ranking. The
attacker column makes the distinction explicit; CIs cover sampling noise only.

'''+text[end:]

for name in ('2v3-hybrid','2v4-hybrid','3v3-hybrid','4v2-hybrid','3v4-hybrid','4v3-hybrid','3v2'):
    r=rows[name];first,second=name.split('-')[0].split('v')
    state='Parked' if name=='2v3-hybrid' else 'Done' if name=='3v2' else 'Rotating'
    kind='hybrid' if name.endswith('hybrid') else 'neural'
    replacement=(f'| {first} | {second} | {state}; {kind} O4 at {r["iteration"]:,} | '
        +score(r['target_p1_win'],r['target_p1_ci95'])+' | '
        +score(r['target_p2_win'],r['target_p2_ci95'])
        +f' | {100*r["exploitability_estimate"]:.3f}% [{100*r["low"]:.3f}%, {100*r["high"]:.3f}%] |')
    text=re.sub(rf'^\| {first} \| {second} \|.*$',lambda _:replacement,text,flags=re.M)

start=text.index('| P1 cards |');end=text.index('\n\n',start)
table=[]
for line in text[start:end].splitlines():
    # Drop an already rendered attacker column before rebuilding it.
    if len(line.split('|')) == 9:
        line='|'.join(line.split('|')[:-2])+'|'
    if line.startswith('| P1 cards'):line+=' Attacker |'
    elif line.startswith('| ---'):line+=' --- |'
    else:
        cells=[c.strip() for c in line.split('|')[1:-1]]
        method=('Optimized start + D1' if cells[:2]==['4','4'] else
                '—' if cells[2]=='Not trained' else 'Direct D1')
        line+=f' {method} |'
    table.append(line)
text=text[:start]+'\n'.join(table)+text[end:]
start=text.index('The eight non-4v4 evaluated allocations use') if 'The eight non-4v4 evaluated allocations use' in text else text.index('The six neural rows use')
end=text.index('**3v2 precision completed:**',start)
text=text[:start]+'''The eight non-4v4 evaluated allocations use each seat's own tensor D1 attacker:
4,194,304 games/seat for3v2 and1,048,576 for the others. Their gap CIs use the
evaluator's paired score covariance. The stronger4v4 evaluation is detailed below.

'''+text[end:]
if 'Active training on VM58022207:' in text:
    start=text.index('Active training on VM58022207:')
    text=text[:start]+'''[Recipe history](69_claim_neural_cfr_plus_recipe_and_lessons.md)
and [asymmetric implementation](asymmetric_hand_sizes.md).
'''
marker='## 4v4 evidence (69 claims)\n'
if '### Why its gap is not directly comparable' in text:
    start=text.index('### Why its gap is not directly comparable')
    end=text.index('**All 27 rho/reference evaluations',start)
    text=text[:start]+text[end:]
text=text.replace(marker,marker+'''
### Why its gap is not directly comparable to the other allocations

For the same extended rho07 P2 policy, direct D1 gives **49.3498%** target
wins, while optimized first two P1 decisions + own frozen D1 gives
**48.7711%**: the stronger attack finds another **0.5787 percentage points**.
That difference alone increases a combined two-seat gap by0.5787points if
the P1 measurement is held fixed. This does not quantify the corresponding
P1-side difference, or establish the true exploitability of either seat.
We retain the stronger4v4 result and label it, rather than weakening evaluation
to make its headline gap look comparable. A fairer common-method comparison
would report direct-D1 and stronger-attack gaps separately for every allocation.

''')
path.write_text(text,encoding='utf-8')
for name in rows:
    if name.endswith('-hybrid'):
        r=rows[name]
        print(name,r['iteration'],round(100*r['exploitability_estimate'],4))
