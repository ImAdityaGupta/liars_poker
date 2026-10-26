"""Plot the saved matched-context suffix audit; no policy inference."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/figures'
d=json.loads((OUT/'cfr69_hybrid_suffix_behavior_12500.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
refs=['B_selfplay','hybrid_selfplay'];names=['B self-play states','Hybrid self-play states']
groups=[('P1','third'),('P1','fourth_plus'),('P2','third'),('P2','fourth_plus')]
fig,axes=plt.subplots(3,2,figsize=(13,11),layout='constrained');fig.set_facecolor('#f6f8fc')
for j,ref in enumerate(refs):
    for i,(metric,title,scale) in enumerate([('call','Call probability (%)',100),
            ('entropy_bits','Action entropy (bits)',1),('raise_jump','Mean raise jump (claim positions)',1)]):
        ax=axes[i,j]
        for k,(p,color) in enumerate([('B','#8196b2'),('hybrid','#188f89')]):
            rows=[d['panels'][ref][s][g]['policies'][p][metric] for s,g in groups]
            v=np.array([r['mean'] for r in rows])*scale
            ci=np.array([r['ci95'] for r in rows])*scale
            ax.bar(np.arange(4)+(k-.5)*.34,v,width=.34,color=color,label=('B' if p=='B' else 'Hybrid 12,500'),
                yerr=np.stack([v-ci[:,0],ci[:,1]-v]),capsize=3)
            for x,y in zip(np.arange(4)+(k-.5)*.34,v):ax.text(x,y+.02*max(v),f'{y:.2f}',ha='center',va='bottom',fontsize=8)
        ax.set(xticks=np.arange(4),xticklabels=['P1 third','P1 fourth+','P2 third','P2 fourth+'],ylabel=title)
        ax.grid(axis='y',alpha=.12);ax.margins(y=.15)
        if i==0:ax.set_title(names[j],fontsize=14,weight='bold');ax.legend(frameon=False,fontsize=9)
fig.suptitle('Later play: query B and the learned suffix at exactly the same inputs',fontsize=16,weight='bold')
fig.supxlabel('131,072 deals per reference panel. Shared reach weights within each panel. Error bars: deal-clustered 95% sampling CIs.',fontsize=10)
fig.savefig(OUT/'cfr69_hybrid_suffix_behavior.png',dpi=170);plt.close(fig)

def label(i):
    f,r=d['claims'][i]
    if f=='RankHigh':return str(r)+'h'
    if f=='Pair':return str(r)*2
    if f=='Trips':return str(r)*3
    if f=='Quads':return str(r)*4
    if f=='TwoPair':
        low,high=[(lo,hi) for hi in range(2,7) for lo in range(1,hi)][r]
        return str(high)*2+str(low)*2
    trip,pair=[(t,p) for t in range(1,7) for p in range(1,7) if t!=p][r]
    return str(trip)*3+str(pair)*2

fig,axes=plt.subplots(1,2,figsize=(16,6),layout='constrained');fig.set_facecolor('#f6f8fc')
for ax,s in zip(axes,['P1','P2']):
    rows=d['panels']['hybrid_selfplay']['top_roots'][s][:6]
    values=[];labels=[]
    for r in rows:
        delta=np.array(r['hybrid'])-np.array(r['B'])
        values.append([delta[0]]+[delta[np.array(g)+1].sum() for g in d['groups']])
        labels.append(' → '.join(label(i) for i in r['history'])+f"\nreach {r['reach']*100:.2f}%; TV {r['tv']*100:.1f}%")
    val=np.array(values)*100
    ax.imshow(val,cmap='RdBu',vmin=-35,vmax=35,aspect='auto')
    ax.set(yticks=range(len(rows)),yticklabels=labels,xticks=range(7),xticklabels=['Call','High','Pair','Two pair','Trips','Full house','Quads'],
        title=f'{s} third decision: largest reach-weighted changes')
    ax.tick_params(axis='x',labelrotation=40)
    for y in range(len(rows)):
        for x in range(7):ax.text(x,y,f'{val[y,x]:+.1f}',ha='center',va='center',fontsize=9,color='white' if abs(val[y,x])>22 else '#172d40')
fig.suptitle('Hybrid minus B action probability, in percentage points',fontsize=17,weight='bold')
fig.supxlabel('Blue: more probability in the hybrid. Red: less. States and private hands weighted by hybrid self-play reach.',fontsize=10)
fig.savefig(OUT/'cfr69_hybrid_suffix_root_changes.png',dpi=170);plt.close(fig)

for ref in refs:
    print('\n',ref)
    for seat in ['P1','P2']:
        for g in ['all_later','third','fourth_plus']:
            q=d['panels'][ref][seat][g]
            print(seat,g,'visits',round(q['expected_visits_per_game'],4),'TV',round(100*q['action_tv']['mean'],3))
            for p in ['B','hybrid']:
                print(p,{k:round(v['mean'],5) for k,v in q['policies'][p].items()})
print('seconds',d['seconds'])
