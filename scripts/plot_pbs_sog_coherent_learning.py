"""Compact research figure: playing evidence and repeated-learning evidence."""
import json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator,PercentFormatter
ROOT=Path(__file__).resolve().parents[1]
s=json.loads((ROOT/'artifacts/pbs_sog_learning_lab_20261121/summary.json').read_text())

def result(tag,cycle=-1):
    rows=[r for r in s['evaluations'].get(tag,[]) if r['opponent']=='D1' and r['round']==cycle]
    return rows[-1] if rows else None

items=[('CALL reference [legacy]','call_direct',-1),
       ('Initial continuation','matrix_choice_4000_211101_explicit_stableD1',-1),
       ('Learning cycle 1 [legacy]','matrix_cycles',0),
       ('Learning cycle 2 [legacy]','matrix_cycles',1),
       ('Cycle 3: 4,096 labels','matrix_cycles_mixed_large',2)]
continuations=sorted([(tag,r) for tag,rr in s['evaluations'].items()
                      if tag.startswith('matrix_cycles_') and tag!='matrix_cycles_mixed_large'
                      for r in rr if r['opponent']=='D1'],key=lambda z:z[1]['round'])
items.extend((f'Cycle {r["round"]+1}: 4,096 labels',tag,r['round']) for tag,r in continuations)
items.append(('Hybrid 152k','hybrid152_calibration_stableD1',-1))
items=[(name,r) for name,tag,cycle in items if (r:=result(tag,cycle))]
fig,(ax,bx)=plt.subplots(1,2,figsize=(14.5,max(6.4,.6*len(items)+1.7)),gridspec_kw={'width_ratios':[1.35,1]})
for i,(name,r) in enumerate(items):
    a,b=r['scores']['P1'],r['scores']['P2'];gap=100-a['win_percent']-b['win_percent']
    half=math.hypot((a['ci95'][1]-a['ci95'][0])/2,(b['ci95'][1]-b['ci95'][0])/2)
    color='#79848f' if '[legacy]' in name else '#2068a3' if 'Hybrid' in name else '#147d80'
    ax.errorbar(gap,i,xerr=half,fmt='o',ms=7,lw=2,capsize=4,color=color)
    ax.text(17,i,f'{gap:.2f} pp\n{a["n"]}/seat',va='center',ha='right',fontsize=9,color='#283440')
ax.set_yticks(range(len(items)),[n for n,_ in items]);ax.set_ylim(len(items)-.5,-.5);ax.set_xlim(-3,18)
ax.axvline(0,color='#647484',ls=':',lw=1)
ax.set_xlabel('Own-D1 gap (percentage points; lower is better)')
ax.set_title('Own-D1 gap with 95% sampling intervals',fontsize=11,pad=15)
ax.xaxis.set_major_locator(MultipleLocator(5));ax.xaxis.set_minor_locator(MultipleLocator(1))
for seat,color in [('P1','#2068a3'),('P2','#c27621')]:
    rows=[]
    r=result('matrix_choice_4000_211101_explicit_stableD1')
    if r:rows.append((0,r['scores'][seat]))
    rows.extend((r['round']+1,r['scores'][seat]) for r in s['evaluations'].get('matrix_cycles',[]) if r['opponent']=='D1')
    r=result('matrix_cycles_mixed_large',2)
    if r:rows.append((3,r['scores'][seat]))
    rows.extend((r['round']+1,r['scores'][seat]) for _,r in continuations)
    x=[r[0] for r in rows];y=[r[1]['win_percent'] for r in rows]
    errs=[(r[1]['ci95'][1]-r[1]['ci95'][0])/2 for r in rows]
    bx.errorbar(x,y,yerr=errs,marker='o',lw=1.8,capsize=4,color=color,label=seat)
bx.set_xticks(x,['Initial' if i==0 else str(i) for i in x]);bx.set_ylim(39,54)
bx.set_xlabel('Learning checkpoint (cycle 3 changes the data recipe)')
bx.set_ylabel('Win rate against own D1');bx.set_title('Per-seat scores; sample counts vary',fontsize=11,pad=15)
bx.yaxis.set_major_locator(MultipleLocator(5));bx.yaxis.set_minor_locator(MultipleLocator(1))
bx.yaxis.set_major_formatter(PercentFormatter(100,decimals=0));bx.legend(loc='lower left')
for a in (ax,bx):
    a.set_axisbelow(True);a.grid(which='major',alpha=.25);a.grid(which='minor',alpha=.10)
    a.spines[['top','right']].set_visible(False)
fig.suptitle('Coherent continuation-game study',fontsize=15,fontweight='bold')
fig.text(.5,.025,'Private hands integrated; approximate D1 metric, not exact exploitability. Gray rows / cycles 1–2 use the legacy scorer.\nInitial and hybrid: 256 trajectories/seat. Cycles 1–2: 32/seat. Cycles 3 onward: 128/seat.\nCycle 3 changes label count, teacher batching and update budgets; later cycles retain that recipe.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.13,1,.94]);p=ROOT/'docs/figures/pbs_sog_coherent_learning_20261121.png'
fig.savefig(p,dpi=170);print(p)
