"""Paired analysis of independent-trajectory, hidden-hand-integrated scores."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1];out=root/'artifacts/pbs_call_precision_20261114'
names=['call_512','call_2048','fixed_512']
r={k:json.loads((out/f'games_{k}.json').read_text()) for k in names}
assert len({v['seed'] for v in r.values()})==1
def summary(scores):
    v=np.asarray(scores);n=v.shape[1];means=100*v.mean(1);se=100*v.std(1,ddof=1)/np.sqrt(n)
    avg=means.mean();avg_se=np.sqrt(np.square(se).sum())/2
    return dict(per_seat=means.tolist(),seat_ci95=np.stack((means-1.96*se,means+1.96*se),1).tolist(),
                balanced=float(avg),balanced_ci95=[float(avg-1.96*avg_se),float(avg+1.96*avg_se)])
results={'policies':{k:summary(v['scores']) for k,v in r.items()},'paired_differences':{}}
for k in names[1:]:results['paired_differences'][k+' minus call_512']=summary(np.asarray(r[k]['scores'])-np.asarray(r['call_512']['scores']))
results['note']='Win rates and paired differences versus hybrid152k; not exploitability. Independent validation seed, 1024 trajectories per seat. Normal intervals across independent trajectories after exact hidden-hand integration.'
(out/'paired_summary.json').write_text(json.dumps(results,indent=2))
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
labels=['CALL leaves\n512 updates','CALL leaves\n2,048 updates','Frozen policy leaves\n512 updates']
for seat,dx,color,label in [(0,-.12,'#477bb0','As P1'),(1,.12,'#249d87','As P2')]:
    mean=np.array([results['policies'][k]['per_seat'][seat] for k in names])
    width=np.array([(results['policies'][k]['seat_ci95'][seat][1]-results['policies'][k]['seat_ci95'][seat][0])/2 for k in names])
    axes[0].errorbar(np.arange(3)+dx,mean,yerr=width,fmt='o',capsize=5,label=label,color=color)
axes[0].axhline(50,ls='--',color='#888',lw=1);axes[0].set_xticks(range(3),labels)
axes[0].set(ylabel='Win rate against hybrid152k (%)',title='No-network resolvers: 1,024 trajectories per seat',ylim=(42,53));axes[0].legend()
bars=axes[1].bar(labels,[r[k]['seconds']/60 for k in names],color=['#477bb0','#e1a33f','#9b81b9'])
axes[1].bar_label(bars,fmt='%.1f min',padding=4)
axes[1].set(ylabel='Total measured GPU evaluation minutes',title='More solving did not improve this shallow policy',ylim=(0,22))
for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.savefig(root/'docs/figures/pbs_simple_gameplay_20261114.png',dpi=175)
print(json.dumps(results,indent=2))
