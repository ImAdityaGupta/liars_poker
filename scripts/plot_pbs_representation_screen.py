"""Publication figures from small exported screen JSONs; no checkpoint loading."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator,AutoMinorLocator,MaxNLocator

root=Path(__file__).resolve().parents[1]
data=root/'artifacts/pbs_representation_results_20261110'
out=root/'docs/figures';out.mkdir(exist_ok=True)
rows=json.loads((data/'results.json').read_text())['candidates']
transfer=json.loads((data/'transfer.json').read_text())
later={r['candidate']:r['later']['all']['weighted_rmse'] for r in transfer['candidates']}
groups={}
for r in rows:groups.setdefault(r['candidate'],[]).append(r)
summary=[]
for name,rs in groups.items():
    summary.append(dict(candidate=name,seeds=len(rs),
        validation=float(np.mean([r['fit']['rmse']['all'] for r in rs])),
        test=float(np.mean([r['test']['all']['weighted_rmse'] for r in rs])),
        later=float(np.mean([later[f"{name}_s{r['seed']}"] for r in rs])),
        fit_seconds=float(np.mean([r['fit']['seconds'] for r in rs])),
        parameters=rs[0]['parameters'],inputs=rs[0]['inputs']))
(data/'summary.json').write_text(json.dumps(summary,indent=2))

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
    'axes.spines.right':False,'figure.facecolor':'#f6f8fb','axes.facecolor':'white',
    'axes.titleweight':'bold','savefig.facecolor':'#f6f8fb'})
labels={'base':'Current inputs','structured':'Claim + hand summaries','shared':'Shared hand decoder',
    'shared_deep':'Larger shared decoder','mean':'Public value + hand deviations','shared_mean':'Shared decoder + public value',
    'policy_base':'Fixed-policy baseline','policy_structured':'Policy baseline + summaries',
    'policy_dual':'Policy baseline + CALL features','scaled':'Scaled probability inputs',
    'structured_scaled':'Summaries + scaled probabilities','density':'Log-density inputs',
    'structured_density':'Summaries + log-density','rational':'Rational output head',
    'warm_base':'Same model, extra fitting','warm_structured':'Add claim/hand summaries',
    'warm_scaled':'Rescale probability inputs','warm_augmented_density':'Add summaries + log-density'}
labels.update(conditional_shared='Shared decoder + conditional opponent',
    warm_conditional='Conditional opponent summaries')
fig=plt.figure(figsize=(17,10));grid=fig.add_gridspec(2,2,width_ratios=[1.15,1])
axes=[fig.add_subplot(grid[:,0]),fig.add_subplot(grid[0,1]),fig.add_subplot(grid[1,1])]
cold=sorted([r for r in summary if not r['candidate'].startswith('warm')],key=lambda r:r['validation'])
warm=sorted([r for r in summary if r['candidate'].startswith('warm')],key=lambda r:r['validation'])
for ax,group,key,title in [(axes[0],cold,'test','Cold fits: reserved test'),
    (axes[1],warm,'test','Warm fits: reserved test'),(axes[2],warm,'later','Warm fits: later B positions')]:
    names=[r['candidate'] for r in group];ys=np.arange(len(names))
    for y,name in zip(ys,names):
        vals=[r['test']['all']['weighted_rmse'] if key=='test' else later[f"{name}_s{r['seed']}"] for r in groups[name]]
        ax.plot(vals,[y]*len(vals),'o',color='#176c9c',alpha=.85,ms=6)
        ax.plot([min(vals),max(vals)],[y,y],color='#176c9c',lw=2)
    ax.set_yticks(ys,[labels[n] for n in names]);ax.invert_yaxis();ax.set_title(title,pad=18)
    ref=transfer['source_model'][key]['all']['weighted_rmse']
    ax.axvline(ref,color='#b95022',ls='--',lw=1.5,label='Original B18')
    ax.set_xlabel('Belief-weighted RMSE (lower is better)');ax.grid(axis='x',alpha=.3)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.xaxis.set_minor_locator(AutoMinorLocator());ax.grid(axis='x',which='minor',alpha=.13)
    ax.legend(loc='lower right',fontsize=9)
axes[0].set_xlim(.098,.133)
fig.suptitle('New representations offer small fitting gains; retaining learned weights matters much more',fontsize=16,y=.98)
fig.text(.5,.01,'Two fitting seeds per candidate. Ordered by validation error. Dots show seeds, not confidence intervals.\nTargets are bootstrapped search labels; lower prediction error is not proof of stronger play.',ha='center',fontsize=10)
fig.tight_layout(rect=(0,.065,1,.94),w_pad=3,h_pad=4)
fig.savefig(out/'pbs55_representation_screen_20261110.png',dpi=165);plt.close(fig)

source=transfer['source_model']['test'];selected=next(r for r in rows if r['candidate']=='warm_augmented_density' and r['seed']==101)
strata=['early','middle','late','selfplay','queries','narrow','broad'];names=['Early claims','Middle claims','Late claims','Self-play roots','Internal queries','Concentrated beliefs','Broad beliefs']
fig,axes=plt.subplots(1,2,figsize=(13,5.4))
y=np.arange(len(strata));width=.35
for ax,seat in zip(axes,(0,1)):
    ax.barh(y-width/2,[source[s]['weighted_seat_rmse'][seat] for s in strata],height=width,color='#8b9dad',label='Original B18')
    ax.barh(y+width/2,[selected['test'][s]['weighted_seat_rmse'][seat] for s in strata],height=width,color='#167e89',label='Selected warm feature fit')
    ax.set_yticks(y,names);ax.invert_yaxis();ax.set_title(f'P{seat+1} values');ax.set_xlabel('Belief-weighted RMSE');ax.grid(axis='x',alpha=.25)
    ax.xaxis.set_minor_locator(AutoMinorLocator());ax.legend(fontsize=9)
fig.suptitle('Where prediction remains difficult: P2, internal queries and concentrated beliefs',fontweight='bold',fontsize=14)
fig.tight_layout(rect=(0,0,1,.94));fig.savefig(out/'pbs55_representation_strata_20261110.png',dpi=165);plt.close(fig)
print(json.dumps(summary,indent=2))
