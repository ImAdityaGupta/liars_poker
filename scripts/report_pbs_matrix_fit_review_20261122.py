"""Local, reproducible figure for the saved-data fitting audit."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT/'artifacts/pbs_matrix_fit_review_20261122'
audit = json.loads((EVIDENCE/'audit.json').read_text())
fit = json.loads((EVIDENCE/'fit_objective.json').read_text())
cycles = list(range(17, 22))
sets = ['original_fixed']+[f'cycle{i}_heldout' for i in range(18, 22)]
values = np.array([[audit['models'][str(c)]['datasets'][s]['posterior_rmse']
                    for c in cycles] for s in sets])

plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.4, 4.6), constrained_layout=True)
ax.imshow(values, cmap='Blues', vmin=.215, vmax=.295, aspect='auto')
ax.set_xticks(range(5), cycles)
ax.set_yticks(range(5), ['Original fixed (207)']+[f'Cycle {i} set ({audit["models"]["17"]["datasets"][s]["n"]})'
                                          for i, s in zip(range(18,22), sets[1:])])
for (y,x), value in np.ndenumerate(values):
    ax.text(x,y,f'{value:.4f}',ha='center',va='center',color='white' if value>.265 else '#102b42')
ax.set_xlabel('Saved model: completed learning cycle')
ax.set_title('Compare models across each row\nSame held-out inputs and targets within a row', loc='left', fontweight='bold')

for arm, label, color in [('raw_existing','Existing raw-payoff fit','#ac6430'),
                           ('projected_payoff','Project payoffs into valid range','#087e79')]:
    rows=fit['arms'][arm]
    bx.plot([r['step'] for r in rows],[r['fresh_valid'] for r in rows],'-o',color=color,label=label)
    bx.annotate(f'{rows[-1]["fresh_valid"]:.4f}',(rows[-1]['step'],rows[-1]['fresh_valid']),
                xytext=(-5,9),textcoords='offset points',ha='right',color=color)
bx.set_xlabel('Additional Adam updates on fixed saved data')
bx.set_ylabel('Fresh held-out posterior-weighted RMSE')
bx.set_title('Isolated fit from the same cycle-21 policy\nSame Adam state, batches and update budget',loc='left',fontweight='bold')
bx.xaxis.set_major_locator(MultipleLocator(1000));bx.xaxis.set_minor_locator(MultipleLocator(250))
bx.yaxis.set_major_locator(MultipleLocator(.01));bx.yaxis.set_minor_locator(MultipleLocator(.002))
bx.grid(which='major',alpha=.3);bx.grid(which='minor',alpha=.12)
bx.legend(loc='lower left',fontsize=9)
fig.suptitle('Fitting audit: changing test sets explain the jump; payoff constraints improve the fit',fontsize=13,fontweight='bold')
path=ROOT/'docs/figures/pbs_matrix_fit_review_20261122.png'
fig.savefig(path,dpi=170);plt.close(fig)
print(path)
