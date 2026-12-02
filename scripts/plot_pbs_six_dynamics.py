"""Plot saved root telemetry and CPU-only response audit; no GPU work."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator,PercentFormatter

root=Path(__file__).resolve().parents[1]
base=root/'artifacts/pbs_uniform_six_20261129'
d=json.loads((base/'production_dynamics_review.json').read_text())
snapshot=root/'docs/data/pbs_six_average_reset_20261130.json'
reset=2262
if snapshot.exists():
    saved=json.loads(snapshot.read_text(encoding='utf-8-sig'))
    rows=[dict(update=r['update'], **{k:dict(claim_percent=r['claims'][k]) for k in ('current','average')}) for r in saved['history']]
else:
    rows=[json.loads(line) for line in (base/'production_review_training.jsonl').read_text().splitlines()]
x=np.array([r['update'] for r in rows]);colors=['#2563eb','#7c3aed','#059669','#d97706','#dc2626','#0891b2']
def average_line(ax, values, **kwargs):
    # Separate windows: never draw a connecting segment across the reset.
    values=np.asarray(values)
    for mask in (x<=reset,x>reset):
        ax.plot(x[mask],values[mask],**kwargs)
        kwargs.pop('label',None)
def mark_reset(ax):
    if x[-1]>reset:
        ax.axvline(reset+.5,color='#9333ea',ls=':',lw=1.5)
        ax.axvspan(reset+.5,x[-1],color='#fef3c7',alpha=.35)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
for ax,offset,title in [(axes[0,0],0,'High cards: current iterate'),(axes[0,1],6,'Pairs: current iterate'),
                         (axes[1,0],0,'High cards: linear played average'),(axes[1,1],6,'Pairs: linear played average')]:
    field='current' if ax in axes[0] else 'average'
    for i,color in enumerate(colors):
        values=[r[field]['claim_percent'][offset+i] for r in rows]
        if field=='average':average_line(ax,values,label=f'Rank {i+1}',color=color,lw=1.3)
        else:ax.plot(x,values,label=f'Rank {i+1}',color=color,lw=1.3)
    mark_reset(ax)
    ax.set(title=title,xlabel='Completed CFR+ updates',ylabel='Opening probability (%)',xlim=(100,x[-1]),ylim=(0,45 if offset else 12))
    ax.grid(alpha=.3);ax.grid(which='minor',alpha=.12);ax.xaxis.set_minor_locator(AutoMinorLocator());ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_major_formatter(PercentFormatter(100));ax.legend(ncol=3,fontsize=8)
fig.suptitle(f'Opening actions split by rank through update {x[-1]:,}\nPurple boundary: averages reset after 2,262; regrets retained. Shaded: new average window.',fontsize=13)
for ext in ('png','svg'):fig.savefig(root/f'docs/figures/pbs_six_detailed_openings_20261130.{ext}',dpi=150)
for offset,kind in [(0,'high'),(6,'pair')]:
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for i,ax in enumerate(axes.flat):
        ax.plot(x,[r['current']['claim_percent'][offset+i] for r in rows],color=colors[i],lw=1.6,label='Current iterate')
        average_line(ax,[r['average']['claim_percent'][offset+i] for r in rows],color='#667085',lw=1.2,ls='--',label='Played average (separate windows)')
        mark_reset(ax)
        ax.set(title=f"{'High card' if kind=='high' else 'Pair'} {i+1}",xlabel='Completed CFR+ updates',ylabel='Opening probability (%)',xlim=(100,x[-1]))
        ax.grid(alpha=.3);ax.grid(which='minor',alpha=.12)
        ax.xaxis.set_minor_locator(AutoMinorLocator());ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_major_formatter(PercentFormatter(100))
    axes[0,0].legend(fontsize=8)
    fig.suptitle(f"{'High-card' if kind=='high' else 'Pair'} openings by rank through update {x[-1]:,}\nColored = current; dashed gray = played average; separate vertical scales.\nPurple boundary: average reset after 2,262; shaded = new window, weights restart at 1.",fontsize=13)
    for ext in ('png','svg'):fig.savefig(root/f'docs/figures/pbs_six_current_{kind}_ranks_20261130.{ext}',dpi=150)
if '--opening-only' in sys.argv:
    print(json.dumps(dict(source_updates=int(x[-1]),reset_after=reset)))
    sys.exit(0)
fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
recent=[i for i in range(1,len(rows)) if x[i]>=x[-1]-400]
peak=max(recent,key=lambda i:sum(rows[i]['current']['claim_percent'][:6])-sum(rows[i-1]['current']['claim_percent'][:6]))
cycle=int(x[peak]);cycle_left=cycle-30;cycle_right=min(int(x[-1]),cycle+55)
for i in range(5):axes[0].plot(x,[r['current']['claim_percent'][i] for r in rows],label=f'High {i+1}',color=colors[i],lw=1.7)
for i in range(3,6):axes[1].plot(x,[r['current']['claim_percent'][6+i] for r in rows],label=f'Pair {i+1}',color=colors[i],lw=1.7)
for ax,title in zip(axes,['Lower high cards return sharply','Established pair choices lose probability']):
    ax.set(title=title,xlabel='Completed CFR+ updates',ylabel='Current opening probability (%)',xlim=(cycle_left,cycle_right))
    ax.grid(alpha=.3);ax.grid(which='minor',alpha=.12);ax.xaxis.set_minor_locator(AutoMinorLocator());ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_major_formatter(PercentFormatter(100));ax.legend(fontsize=8)
for ax,indices in zip(axes,[range(5),range(9,12)]):
    visible=[r['current']['claim_percent'][i] for r in rows if cycle_left<=r['update']<=cycle_right for i in indices]
    lo,hi=min(visible),max(visible);pad=max(.02,(hi-lo)*.08)
    ax.set_ylim(max(0,lo-pad),hi+pad)
    if cycle_left<=reset<=cycle_right:mark_reset(ax)
fig.suptitle(f'Recent oscillation up close: updates {cycle_left:,}–{cycle_right:,}\nCurrent iterate only; source telemetry through update {x[-1]:,}',fontsize=13)
for ext in ('png','svg'):fig.savefig(root/f'docs/figures/pbs_six_cycle_zoom_20261130.{ext}',dpi=150)
fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
for ax,c in zip(axes.flat,[0,5,8,9,10,11]):
    for key,label,color in [('call','Call','#dc2626'),('high','Higher high card','#2563eb'),('pair','Pair','#d97706'),('higher','Two pair or higher','#059669')]:
        xx=[r['update'] for r in d['history']];yy=[r['average'][c][key] for r in d['history']]
        xx=np.asarray(xx);yy=np.asarray(yy)
        for j,mask in enumerate((xx<=reset,xx>reset)):
            ax.plot(xx[mask],yy[mask],label=label if j==0 else None,color=color,lw=1.7)
    if xx[-1]>reset:
        ax.axvline(reset+.5,color='#9333ea',ls=':',lw=1.5)
        ax.axvspan(reset+.5,xx[-1],color='#fef3c7',alpha=.35)
    ax.set(title=f"P2 after {'high card' if c<6 else 'pair'} {c%6+1}",xlabel='Completed CFR+ updates',ylabel='Conditional response (%)',xlim=(100,xx[-1]),ylim=(0,100))
    ax.grid(alpha=.3);ax.grid(which='minor',alpha=.12);ax.xaxis.set_minor_locator(AutoMinorLocator());ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_major_formatter(PercentFormatter(100))
axes[0,0].legend(fontsize=8)
fig.suptitle(f"First response under both averaged policies through update {d['source_updates']:,}, including deck blockers\nPurple boundary: both averages restart after 2,262; curves do not connect across windows.",fontsize=13)
for ext in ('png','svg'):fig.savefig(root/f'docs/figures/pbs_six_first_response_20261130.{ext}',dpi=150)
small=[]
for e in d['jumps']:
    delta=e['action_delta_pp']
    small.append(dict(update=e['update'],high_jump_pp=e['high_jump_pp'],high6_delta_pp=delta[5],
        pair_delta_pp=sum(delta[6:12]),higher_delta_pp=sum(delta[12:]),uniform_root_deal_percent=e['uniform_root_deal_percent_after'],
        top_hand=e['contributors'][0]['hand'],top_hand_contribution=e['contributors'][0]['high_jump_contribution_pp'],
        response_changes=[dict(claim=a['claim'],call_delta_pp=b['call']-a['call'],pair_delta_pp=b['pair']-a['pair'])
                          for a,b in zip(e['response_call_before'],e['response_call_after'])]))
summary=dict(source_updates=d['source_updates'],average_validation_max_pp=d['average_validation_max_pp'],jumps=small,
             publications=d['publications'],latest_response=[{k:v for k,v in r.items() if k!='marginal'} for r in d['history'][-1]['average']])
(root/'docs/data/pbs_six_dynamics_20261130.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(dict(source_updates=d['source_updates'],jumps=[{k:v for k,v in r.items() if k!='response_changes'} for r in small],
                     response_changes_1288=next((r['response_changes'] for r in small if r['update']==1288),None)),indent=2))
