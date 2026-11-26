"""Plot prediction and actual-policy D1 evidence on the same finite candidates."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator,PercentFormatter
ROOT=Path(__file__).resolve().parents[1]
s=json.loads((ROOT/'artifacts/pbs_sog_learning_lab_20261121/summary.json').read_text())
names=[('CALL only',None,.6845556),('Small · 1,024','small_211101',.395327),
       ('Large · 1,024','large_211101',.426988),('Small · 6,268','small_expanded_211101',.326018),
       ('Small · +query coverage','small_coverage_211101',.296673)]
for tag,label,rmse in [('small_coverage_211101_floor','Coverage + CALL floor',.28999948),
                       ('small_floorfit_211101_floor','Fit with CALL floor',.30245198),
                       ('matrix_4000_211101','Fixed payoff matrices',.37664041),
                       ('matrix_choice_4000_211101','CALL-or-matrix leaf game',None),
                       ('matrix_choice_4000_211101_explicit','Explicit continuation choices',.333068),
                       ('matrix_choice_4000_211101_explicit_confirm128','Explicit choices, 128/seat',.333068),
                       ('call_direct','CALL only, 128/seat',.6845556)]:
    if tag in s['evaluations']:names.append((label,tag,rmse))
for row in s['evaluations'].get('cycles_floor',[]):
    if row['opponent']!='D1':continue
    cycle=row['round']
    fit=[z for z in s['studies'].get('cycles_floor',[]) if z.get('stage')=='fit' and z.get('cycle')==cycle]
    rmse=fit[-1]['original_valid']['weighted_rmse'] if fit else None
    names.append((f'Constrained learning cycle {cycle+1}',f'cycles_floor:{cycle}',rmse))
for row in s['evaluations'].get('matrix_cycles',[]):
    if row['opponent']!='D1':continue
    cycle=row['round'];fits=[z for z in s['studies'].get('matrix_cycles',[]) if z.get('stage')=='fit' and z.get('cycle')==cycle]
    rmse=fits[-1]['original_valid'] if fits else None
    names.append((f'Explicit-game learning cycle {cycle+1}',f'matrix_cycles:{cycle}',rmse))
fig,axes=plt.subplots(1,2,figsize=(13.6,max(5,.52*len(names)+1.8)),gridspec_kw={'width_ratios':[1,1.2]})
for i,(label,tag,rmse) in enumerate(names):
    if rmse is not None:axes[0].barh(i,rmse,height=.55,color='#3c78a8' if tag else '#8694a4')
    folder,cycle=(tag.split(':') if tag and ':' in tag else (tag,-1))
    rows=s['evaluations'].get(folder,[]) if tag else s['reference_evaluations']
    r=next((r for r in rows if r['opponent']=='D1' and r['round']==int(cycle)),None)
    if not r:continue
    for seat,shift,color in [('P1',-.13,'#2068a3'),('P2',.13,'#c27621')]:
        z=r['scores'][seat];lo,hi=z['ci95'];m=z['win_percent']
        axes[1].errorbar(m,i+shift,xerr=[[m-lo],[hi-m]],fmt='o',color=color,capsize=3,label=seat if i==0 else None)
axes[0].set_yticks(range(len(names)),[n[0] for n in names]);axes[1].set_yticks(range(len(names)),['']*len(names))
for a in axes:a.invert_yaxis();a.set_axisbelow(True);a.grid(axis='x',which='major',alpha=.3);a.grid(axis='x',which='minor',alpha=.12)
axes[0].set_xlabel('Held-out value RMSE (same 207 inputs; lower is better)')
axes[0].xaxis.set_major_locator(MultipleLocator(.1));axes[0].xaxis.set_minor_locator(MultipleLocator(.05))
axes[0].axvline(.317314,color='#7b4f9e',ls='--',label='Unfitted HALF baseline');axes[0].legend(loc='lower right',fontsize=8)
axes[1].set_xlabel('Win rate against each policy’s own D1 (higher is better)')
axes[1].xaxis.set_major_locator(MultipleLocator(5));axes[1].xaxis.set_minor_locator(MultipleLocator(1));axes[1].xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
axes[1].legend(loc='lower right');axes[1].set_xlim(-5 if 'matrix_4000_211101' in s['evaluations'] else 25,55)
fig.suptitle('Value prediction and actual-policy strength measure different failures',fontsize=14)
fig.text(.5,.02,'D1: 32 trajectories per seat, or 128 where labelled; private hands integrated; 95% sampling intervals. Approximate attack metric.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.07,1,.94]);path=ROOT/'docs/figures/pbs_sog_lab_strength_20261121.png';fig.savefig(path,dpi=165);print(path)
