"""Final compact figure for deterministic-baseline follow-ups."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
def read(p):return json.loads((root/'artifacts'/p).read_text())

fit=read('pbs_shallow_curriculum_20261114/fit/results.json')
proto=read('pbs_prototype_baseline_20261114/results.json')
menu=read('pbs_prototype_callmenu_v2_20261114/results.json')
audit=read('pbs_baseline_call_floor_20261114/results.json')['models']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(16,4.8),layout='constrained')

names=['Half mixture','Fresh shallow 128','Nearest saved profile','Smooth saved profiles','Menu 64','Menu 64 + CALL/neutral']
values=[.1453788,.0888735,proto['arms']['nearest']['fresh_test']['rmse'],proto['arms']['smooth']['fresh_test']['rmse'],proto['menu']['64']['test']['rmse'],menu['menu']['64']['test']['rmse']]
bars=axes[0].barh(names,values,color=['#8fa6bd','#279a83','#c0c5cd','#c0c5cd','#a68ac3','#8566b0'])
axes[0].bar_label(bars,fmt='%.3f',padding=3,fontsize=9);axes[0].invert_yaxis()
axes[0].set(title='Raw value prediction: adaptation matters',xlabel='Fresh held-out RMSE',xlim=(0,.4))

for arm,label,color in [('control','Deeper targets throughout','#668bb2'),('curriculum','Shallow pretraining, then deeper','#279a83')]:
    curves=[fit['arms'][f'{arm}_{s}']['history'] for s in (141920,141921)]
    x=np.array([z['step'] for z in curves[0]])/1000
    yy=np.array([[z['calibration']['objective'] for z in curve] for curve in curves])
    axes[1].plot(x,yy.mean(0),label=label,color=color)
    axes[1].fill_between(x,yy.min(0),yy.max(0),alpha=.14,color=color)
axes[1].axvline(20,color='#777',ls=':',lw=1)
axes[1].set(title='Pretraining: small retained benefit',xlabel='Fitting updates (thousands)',ylabel='Calibration objective RMSE')
axes[1].legend(fontsize=8,loc='upper right')

names=['Teacher targets','B12','Half + correction','Action features','Shallow 128 + correction','Pretrained correction']
keys=['teacher_targets','B12','half','features','shallow128','curriculum']
values=[audit[k]['fresh']['weighted_mean_shortfall'] for k in keys]
bars=axes[2].barh(names,values,color=['#aeb6bf','#668bb2','#8fa6bd','#8fa6bd','#279a83','#a68ac3'])
axes[2].bar_label(bars,fmt='%.4f',padding=3,fontsize=9);axes[2].invert_yaxis()
axes[2].set(title='Acting-player value below immediate CALL',xlabel='Weighted mean shortfall (signed utility)',xlim=(0,.0108))
for i,ax in enumerate(axes):
    ax.grid(axis='both' if i==1 else 'x',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('Deterministic leaf studies: useful structure, but cheap policy reuse loses accuracy',fontsize=14)
fig.savefig(root/'docs/figures/pbs_deterministic_final_20261114.png',dpi=175)
