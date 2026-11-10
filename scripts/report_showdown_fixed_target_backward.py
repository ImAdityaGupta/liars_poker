"""Static report figure for the independently evaluated backward attacker."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator,PercentFormatter
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
d=json.loads((ROOT/'docs/data/showdown_fixed_target_backward_20261102.json').read_text())
names=['direct_d1','cfr','backward'];labels=['Direct D1','CFR early + D1','Backward early + D1']
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.8),gridspec_kw={'width_ratios':[1.3,1]},layout='constrained')
fig.suptitle('2v5 · P1 candidate 3: fixed-target attacker diagnostic',fontsize=16,fontweight='bold')
x=np.arange(3);scores=[d['scores'][n] for n in names];y=np.array([s['mean']*100 for s in scores])
err=np.array([[100*(s['mean']-s['low']) for s in scores],[100*(s['high']-s['mean']) for s in scores]])
ax.errorbar(x,y,yerr=err,fmt='o',color='#007e9b',capsize=5,label='Fresh games · 95% CI',markersize=8)
ax.scatter(x+.12,[d['table']['p1_win_rates'][n]*100 for n in names],marker='s',s=35,color='#dd8d28',label='Estimated-table value')
for xx,yy in zip(x,y):ax.annotate(f'{yy:.3f}%',(xx,yy),xytext=(0,13),textcoords='offset points',ha='center',fontsize=11)
ax.set_xticks(x,labels);ax.set_xlim(-.4,2.5);ax.set_ylim(32.4,34.05)
ax.set_ylabel('P1 target win rate — lower means stronger attack')
ax.yaxis.set_major_locator(MultipleLocator(.5));ax.yaxis.set_minor_locator(MultipleLocator(.1));ax.yaxis.set_major_formatter(PercentFormatter(100))
ax.legend(loc='lower left',fontsize=9)
keys=['backward_minus_direct_d1','backward_minus_cfr'];changes=[d['paired_differences'][k] for k in keys]
by=[-r['mean']*100 for r in changes];be=np.array([[100*(r['high']-r['mean']) for r in changes],[100*(r['mean']-r['low']) for r in changes]])
bx.errorbar(by,[1,0],xerr=be,fmt='o',capsize=5,color='#007e9b',markersize=8)
bx.set_yticks([1,0],['Versus direct D1','Versus CFR attacker']);bx.set_ylim(-.6,1.6);bx.set_xlim(0,1.3)
bx.set_xlabel('Backward attacker gain (percentage points)')
bx.xaxis.set_major_locator(MultipleLocator(.25));bx.xaxis.set_minor_locator(MultipleLocator(.05))
for yy,xx in zip([1,0],by):bx.annotate(f'+{xx:.3f} pp',(xx,yy),xytext=(0,14),textcoords='offset points',ha='center')
for a in (ax,bx):
    a.set_axisbelow(True);a.grid(which='major',color='#d7dce1');a.grid(which='minor',color='#eef0f2',linewidth=.6)
    a.spines[['top','right']].set_visible(False)
fig.supxlabel('1,048,576 fresh paired games per attacker · seed 2026110203 · fixed target and frozen D1 suffix',fontsize=10)
for ext in ('png','svg'):fig.savefig(ROOT/f'docs/figures/showdown_fixed_target_backward_20261102.{ext}',dpi=180)
