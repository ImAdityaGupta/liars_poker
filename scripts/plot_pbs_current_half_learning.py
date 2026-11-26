"""Small scientific report figure; does not load policies or checkpoints."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator,MaxNLocator

p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_current_half_20261116');a=p.parse_args()
def read(path):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return {}
s=read(Path(a.out)/'summary.json')
es=s.get('evaluations',[]);training=s.get('training',[])
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
colors=['#117a72','#4a63b8']
for seat,ax in enumerate(axes[0]):
    ref=[50.674,50.404][seat]
    ax.axhline(ref,color='#9299a3',ls=':',label='Earlier average-exact half (different backup)')
    if es:
        xs=[e['training_seconds']/3600 for e in es];ys=[e['unit_4096']['per_seat'][seat] for e in es]
        ci=[e['unit_4096']['seat_ci95'][seat] for e in es]
        ax.errorbar(xs,ys,yerr=[[v-b[0] for v,b in zip(ys,ci)],[b[1]-v for v,b in zip(ys,ci)]],fmt='o-',capsize=4,color=colors[seat],label='Half + learned correction')
    ax.axhline(50,color='#666666',alpha=.35);ax.set(title=f'P{seat+1}: wins against hybrid152k',xlabel='Cumulative training time (hours)',ylabel='Win rate (%)')
    ax.legend(fontsize=8)
ax=axes[1,0]
if training:
    ax.plot([v['round'] for v in training],[v['fit']['rmse']['all'] for v in training],'o-',color='#bc6335',label='Protected held-out mix')
else:ax.text(.5,.5,'First learning round in progress',ha='center',transform=ax.transAxes,color='#666666')
ax.set(title='Value fitting to search teachers',xlabel='Completed learning round',ylabel='Weighted RMSE')
ax=axes[1,1]
if training:
    xs=[v['round'] for v in training]
    ax.bar(xs,[v['teacher']['rows'] for v in training],color='#6589b6',label='New protected query labels')
    ax.legend(fontsize=8)
else:ax.text(.5,.5,'Waiting for first labelled round',ha='center',transform=ax.transAxes,color='#666666')
ax.set(title='Actual frontier supervision',xlabel='Completed learning round',ylabel='New labelled PBSs')
for ax in axes.flat:
    ax.grid(alpha=.3);ax.grid(which='minor',alpha=.1);ax.xaxis.set_minor_locator(AutoMinorLocator());ax.yaxis.set_minor_locator(AutoMinorLocator())
for ax in axes[1]:ax.xaxis.set_major_locator(MaxNLocator(integer=True))
fig.suptitle('5v5: deterministic search and repeated residual learning\n95% sampling intervals; fixed-opponent scores, not exploitability',fontsize=14)
path=Path('docs/figures/pbs_current_half_20261116.png');path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=160)
