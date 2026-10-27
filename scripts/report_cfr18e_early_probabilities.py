"""Plot selected early O4 action probabilities across the frozen snapshot audit."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT/'artifacts/cfr18e_early_probabilities.json').read_text())
times = [int(x['snapshot'][:-1]) for x in d['snapshots']]
def series(history, hand, action):
    i = d['histories'].index(history)
    h = d['hands'].index(hand)
    a = d['actions'].index(action)
    return [100*x['probabilities'][i][h][a] for x in d['snapshots']]

panels = [
    ('P1 opening: probability of High 4',
     [([], h, 'RankHigh 4', ','.join(map(str,h))) for h in ([1,2],[1,3],[2,3])], [75]),
    ('P2 holds 1,4 after High 4: raise probabilities',
     [([3], [1,4], f'Pair {r}', f'Pair {r}') for r in (1,2,3,4)], [10,20,60]),
    ('P1 after High 4 → Pair 4: probability of CALL',
     [([3,7], h, 'CALL', ','.join(map(str,h))) for h in ([1,4],[2,4],[3,4])], [20,100/3]),
    ('P2 after High 4: probability of CALL',
     [([3], h, 'CALL', ','.join(map(str,h))) for h in ([1,2],[1,3],[2,3])], []),
]
fig, axes = plt.subplots(2,2,figsize=(12,8),layout='constrained')
evidence = {'snapshots': [{k:x[k] for k in ('snapshot','iteration','exploitability','policy')}
                           for x in d['snapshots']], 'selected_series': []}
for ax, (title, items, refs) in zip(axes.flat, panels):
    for history, hand, action, label in items:
        y = series(history,hand,action)
        ax.plot(times,y,'o-',label=label,linewidth=2,markersize=4)
        evidence['selected_series'].append(dict(history=history,hand=hand,action=action,percent=y))
    for v in refs:
        ax.axhline(v,color='#7e8791',alpha=.55,linestyle=':',linewidth=1)
    ax.set_title(title,loc='left',fontsize=11)
    ax.set_xlabel('Measured training minutes'); ax.set_ylabel('Action probability (%)')
    ax.set_xticks(times); ax.grid(alpha=.15); ax.legend(fontsize=9)
fig.suptitle('18e O4: some early mixtures look simple; others keep moving',fontsize=15)
fig.savefig(ROOT/'docs/figures/cfr18e_early_probabilities_0090m.png',dpi=160)
plt.close(fig)
# Include every opening distribution, and one further stable 50% example.
evidence['actions'] = d['actions']; evidence['hands'] = d['hands']
evidence['opening_probabilities'] = [x['probabilities'][0] for x in d['snapshots']]
evidence['selected_series'].append(dict(history=[3],hand=[2,4],action='Pair 4',
    percent=series([3],[2,4],'Pair 4')))
(ROOT/'docs/data/cfr18e_early_probabilities_0090m.json').write_text(json.dumps(evidence,indent=2)+'\n')
print('Saved selected probability series and figure.')
