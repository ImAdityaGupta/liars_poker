"""Read the lightweight overnight mirror; no policy loading or GPU work."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

root=Path(__file__).resolve().parents[1]
source=root/'artifacts/pbs_baseline_live_20261115/summary.json'
s=json.loads(source.read_text()); rows=s['training']; evaluations=s['evaluations']
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
ax=axes[0,0]
refs=[('Four-ply CALL', [49.23574,49.43928], [[48.92329,49.54820],[48.99357,49.88499]])]
refs += [(f"Half + correction R{e['round']}", e['unit_4096']['per_seat'], e['unit_4096']['seat_ci95']) for e in evaluations]
for j,(name,means,cis) in enumerate(refs):
    ys=[1-j*.23, -j*.23]
    ax.errorbar(means,ys,xerr=[[m-c[0] for m,c in zip(means,cis)],[c[1]-m for m,c in zip(means,cis)]],fmt='o',capsize=4,label=name)
ax.axvline(50,color='#7b8490',ls=':');ax.set_yticks([.88,-.12],['P1','P2'])
ax.set(title='Only round 1 has a completed gameplay score',xlabel='Wins against hybrid152k (%) · 95% CI');ax.legend(fontsize=8)

ax=axes[0,1];xs=[r['round'] for r in rows]
captured=[r['capture']['query_ply'].get('4',0) for r in rows]
labelled=[r['teacher']['query_ply'].get('4',0) for r in rows]
ax.bar([x-.17 for x in xs],captured,width=.34,label='Captured ply-four queries',color='#aab7c7')
ax.bar([x+.17 for x in xs],labelled,width=.34,label='Actually labelled',color='#bc6335')
for x,n in zip(xs,labelled):ax.text(x+.17,n*1.13,str(n),ha='center',fontsize=9)
ax.set(yscale='log',title='Opening-frontier supervision is still sparse',xlabel='Learning round',ylabel='PBS count (log scale)');ax.legend(fontsize=8)

ax=axes[1,0]
for prefix,name,color in [('train','Training frontier','#538f84'),('heldout','Held-out frontier','#bc6335')]:
    ax.plot(xs,[r['after'][f'{prefix}/source1/stratum0']['rmse'] for r in rows],'o-',label=name,color=color)
ax.plot(xs,[r['fit']['rmse']['all'] for r in rows],'o--',label='Whole protected held-out mix',color='#526fa5')
ax.set(title='Fitting gains do not establish stronger play',xlabel='Learning round',ylabel='RMSE against search targets');ax.legend(fontsize=8)

ax=axes[1,1];bottom=[0]*len(rows)
for name,vals,color in [('Collection',[r['collection']['seconds']/60 for r in rows],'#526fa5'),('Query teachers',[r['teacher']['seconds']/60 for r in rows],'#bc6335'),('Fitting',[r['fit']['seconds']/60 for r in rows],'#538f84')]:
    ax.bar(xs,vals,bottom=bottom,label=name,color=color);bottom=[a+b for a,b in zip(bottom,vals)]
ax.set(title='Training cost; evaluation is separate (36.9 min)',xlabel='Learning round',ylabel='Minutes');ax.legend(fontsize=8)
for ax in axes.flat:
    ax.set_axisbelow(True);ax.grid(alpha=.25);ax.xaxis.set_minor_locator(AutoMinorLocator());ax.grid(which='minor',alpha=.1)
for ax in (axes[0,1],*axes[1]):ax.xaxis.set_major_locator(MaxNLocator(integer=True))
fig.suptitle('15 November: half-mixture residual learning overnight review\nThree completed rounds; changing target/hold-out sets; only R1 scored',fontsize=14)
fig.savefig(root/'docs/figures/pbs_baseline_overnight_20261115.png',dpi=160)
totals=dict(rounds=len(rows),ordinary=sum(r['collection']['targets']-1 for r in rows),
    query_labels=sum(r['teacher']['rows'] for r in rows),captured_ply4=sum(captured),labelled_ply4=sum(labelled),
    collection_seconds=sum(r['collection']['seconds'] for r in rows),teacher_seconds=sum(r['teacher']['seconds'] for r in rows),
    fitting_seconds=sum(r['fit']['seconds'] for r in rows),evaluation_seconds=s['active']['evaluation_seconds'],
    frontier_heldout_rows=rows[-1]['after']['heldout/source1/stratum0']['rows'])
(root/'artifacts/pbs_baseline_live_20261115/overnight_analysis.json').write_text(json.dumps(totals,indent=2))
print(json.dumps(totals,indent=2))
