"""Read-only analysis of a saved PBS69 dashboard response."""
import json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
raw=(ROOT/'artifacts/pbs69_live_analysis.json').read_bytes()
data=json.loads(raw.decode('utf-16' if raw.startswith(b'\xff\xfe') else 'utf-8-sig'))
training=data['training'];scores=sorted(data['evaluations'],key=lambda r:r['round'])
records=[]
for r in scores:
    seats=r['seats'];mean=sum(s['win_percent'] for s in seats)/2
    half=98*math.sqrt(sum(s['standard_error']**2 for s in seats))
    records.append(dict(round=r['round'],opponent=r['opponent'],training_hours=r['training_seconds']/3600,
        seats=seats,seat_balanced_win_percent=mean,seat_balanced_ci95=[mean-half,mean+half],
        seconds=r.get('pooled_job_seconds',r.get('seconds'))))
b=[r for r in records if r['opponent']=='B'];changes=[]
for seat in (0,1):
    before,after=b[0]['seats'][seat],b[-1]['seats'][seat]
    change=after['win_percent']-before['win_percent']
    half=196*math.sqrt(before['standard_error']**2+after['standard_error']**2)
    changes.append(dict(seat=seat+1,change_pp=change,ci95=[change-half,change+half]))
collection=sum(r['collection']['seconds'] for r in training)
fitting=sum(r['fit']['seconds'] for r in training)
selected={str(k):sum(r['fit']['selected_step']==k for r in training) for k in (0,500,1000,1500,2000)}
compact=dict(as_of=data['status']['utc'],active=data['active'],status=data['status'],
    scores=records,B_changes=changes,collection_seconds=collection,fitting_seconds=fitting,
    collection_fraction=collection/(collection+fitting),selected_steps=selected,
    completed_evaluation_fraction=data['active']['evaluation_seconds']/(data['active']['evaluation_seconds']+data['active']['training_seconds']),
    current_replay_rows=sum(r['collection']['targets'] for r in training[-4:]),
    training=[dict(round=r['round'],training_hours=r['training_seconds']/3600,targets=r['cumulative_targets'],
        new_targets=r['collection']['targets'],episodes=r['collection']['episodes'],fit=r['fit']) for r in training],
    caveats=['Fixed-opponent performance, not exploitability.',
             'Round3 and15 B use independent evaluation streams; difference CIs cover sampling only.',
             'Validation replay and bootstrapped targets change between rounds; RMSE is not a fixed oracle benchmark.',
             'Current best-opponent evaluation is unfinished and excluded.'])
dest=ROOT/'docs/data/pbs69_learning_progress_20261105.json'
dest.write_text(json.dumps(compact,indent=2)+'\n',encoding='utf-8')
fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
labels=[f"Round {r['round']} vs {r['opponent']}\n{r['training_hours']:.2f} training h" for r in records]
x=np.arange(len(records))
for seat,color in ((0,'#2374ab'),(1,'#d65f26')):
    y=np.array([r['seats'][seat]['win_percent'] for r in records]);ci=np.array([r['seats'][seat]['ci95'] for r in records])
    axes[0].errorbar(x+(seat-.5)*.14,y,yerr=np.stack((y-ci[:,0],ci[:,1]-y)),fmt='o',capsize=4,color=color,label=f'P{seat+1}')
axes[0].set_xticks(x,labels);axes[0].set_ylabel('Win rate (%)');axes[0].set_title('Completed matches: 95% sampling CIs')
axes[0].legend();axes[0].set_ylim(35,57)
for key,color in (('all','#333333'),('early','#2374ab'),('middle','#339966'),('late','#d65f26')):
    rows=[r for r in training if r['fit']['rmse'][key]>0]
    axes[1].plot([r['round'] for r in rows],[r['fit']['rmse'][key] for r in rows],label=key,color=color,lw=1.6)
axes[1].set_xlabel('Training round');axes[1].set_ylabel('Value-target RMSE (−1 to +1 utility)')
axes[1].set_title('Moving validation replay; not oracle error');axes[1].legend(ncol=2)
for ax in axes:
    ax.minorticks_on();ax.grid(which='major',alpha=.25);ax.grid(which='minor',alpha=.1)
figure=ROOT/'docs/figures/pbs69_learning_progress_20261105.png'
fig.savefig(figure,dpi=170);plt.close(fig)
print(json.dumps({k:v for k,v in compact.items() if k not in ('training','scores','status')},indent=2))
print(json.dumps(records,indent=2))
