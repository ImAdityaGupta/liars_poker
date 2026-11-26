"""Static figures for the deterministic leaf screen, from saved JSON only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[1]
f=json.loads((root/'artifacts/pbs_action_features_20261114/paired_results.json').read_text())
s=json.loads((root/'artifacts/pbs_simple_leaf_screen_20261114/results.json').read_text())
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,3,figsize=(16,4.6),layout='constrained')
groups=['fresh_ply4','historical_ply4','historical_ply6','historical_ply8']
x=np.arange(len(groups));q=f['groups']['selected']
axs[0].bar(x-.19,[q[g]['both']['call_rmse'] for g in groups],.38,label='Half + correction',color='#7e93b5')
axs[0].bar(x+.19,[q[g]['both']['half_rmse'] for g in groups],.38,label='+ action features',color='#239c85')
axs[0].set_xticks(x,['Fresh\nply 4','Replay\nply 4','Replay\nply 6','Replay\nply 8'])
axs[0].set(title='Action features: matched two-seed fits',ylabel='Held-out RMSE (signed utility)')
axs[0].legend(fontsize=9)
names=['CALL','Half mix','Shallow\n128','Shallow\n512','Shallow\n2,048','Features\n+ correction']
ys=[s['baselines']['call']['rmse'],s['baselines']['half']['rmse']]+[s['restricted'][str(u)]['rmse'] for u in (128,512,2048)]+[q['fresh_ply4']['both']['half_rmse']]
bars=axs[1].bar(names,ys,color=['#b1bac7','#7e93b5','#edb45a','#edb45a','#edb45a','#239c85'])
axs[1].bar_label(bars,fmt='%.3f',fontsize=9,padding=3)
axs[1].set(title='Same 127 fresh ply-four positions',ylabel='RMSE versus saved deeper targets',ylim=(0,.31))
for mode,offset,color,label in [('half',-.10,'#7e93b5','Half only'),('learned',.10,'#239c85','Half + correction')]:
    rows=s['games'][mode]['seats'];v=np.array([r['win_percent'] for r in rows]);err=np.array([(r['ci95'][1]-r['ci95'][0])/2 for r in rows])
    axs[2].errorbar(np.arange(2)+offset,v,yerr=err,fmt='o',capsize=5,color=color,label=label)
axs[2].axhline(50,color='#555',ls='--',lw=1)
axs[2].set_xticks([0,1],['Research as P1','Research as P2'])
axs[2].set(title='Small gameplay screen vs hybrid152k',ylabel='Research win rate (%)',ylim=(28,55))
axs[2].legend(fontsize=9,loc='lower right')
for ax in axs:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('Cheap game calculations help value prediction; gameplay evidence remains preliminary',fontsize=14)
fig.savefig(root/'docs/figures/pbs_deterministic_screen_20261114.png',dpi=170)
