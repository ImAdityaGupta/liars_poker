"""Analyze exported dashboard measurements; does not run games or alter training."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
d=json.loads((root/'artifacts/cfr69_suffix_dashboard_analysis.json').read_text(encoding='utf-8-sig'))
evals=d['evaluations'];train=d['training'];base=evals[0]['metrics'];last=evals[-1]
print('STATUS',json.dumps({k:d['status'].get(k) for k in ('iteration','status','cumulative_sampled_claim_edges','measured_training_s')}))
for key in base:
    q=last['metrics'][key]
    print(key, 'baseline',round(base[key]['win']*100,4),'latest',round(q['win']*100,4),
          'delta_pp',round(100*(q['win']-base[key]['win']),4),'CI',[round(v*100,4) for v in q['ci95']])
stats=[]
for lo,hi in [(1,25),(26,100),(101,350),(351,600),(601,10000)]:
    rows=[r for r in train if lo<=r['iteration']<=hi]
    if not rows:continue
    item=dict(window=[lo,min(hi,train[-1]['iteration'])],updates=len(rows),
        mean_seconds=float(np.mean([r['seconds'] for r in rows])),
        mean_edges=float(np.mean([r['action_sampling']['sampled_claim_edges'] for r in rows])))
    for p in (0,1):
        fit=[r['regret_fit_metrics'][p] for r in rows]
        item[f'p{p+1}']=dict(
            median_error_over_before=float(np.median([f['e']/f['n'] for f in fit if f['n']>0])),
            fraction_error_increased=float(np.mean([f['e']>f['n'] for f in fit])),
            mean_visits=float(np.mean([f['visits'] for f in fit])),
            mean_unique=float(np.mean([f['visited_infosets'] for f in fit])),
            mean_regret_loss=float(np.mean([r['regret_loss'][p] for r in rows])))
    stats.append(item);print('WINDOW',json.dumps(item))

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(13,4.8))
colors=['#168870','#527cc1','#d68b35']
for seat,ax in enumerate(axes,1):
    for opp,color,label in zip(('fresh_D1','prefix_B','B'),colors,('own fresh D1','other frozen prefix + B','pure B')):
        key=f'P{seat}_{opp}';x=[e['iteration'] for e in evals]
        y=[100*(e['metrics'][key]['win']-base[key]['win']) for e in evals]
        ax.plot(x,y,'o-',lw=2,ms=4,color=color,label=label)
    ax.axhline(0,color='#586570',lw=1,ls='--');ax.grid(alpha=.18)
    ax.set_title(f'P{seat}: change from B suffix',loc='left',fontweight='bold')
    ax.set_xlabel('CFR+ update');ax.set_ylabel('Whole-game win-rate change (percentage points)')
    ax.legend(frameon=False,fontsize=9)
fig.suptitle('Early regression largely recovered; no clear improvement against fresh D1',fontsize=15,fontweight='bold')
fig.text(.5,-.025,'Same evaluation seed at each checkpoint. Curves are point estimates; paired-difference CIs were not saved.',ha='center',fontsize=10)
fig.tight_layout()
fig.savefig(root/'docs/experiments/69_claim/cfr69_neural_suffix_progress_725.png',dpi=170,bbox_inches='tight')
summary=dict(captured_status=d['status'],latest_evaluation=last,baseline=base,windows=stats)
(root/'artifacts/cfr69_suffix_progress_analysis.json').write_text(json.dumps(summary,indent=2))
