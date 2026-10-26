"""Summarize the full-size synthetic-workload timing sweep, not policy quality."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
run=ROOT/'artifacts/cfr69_q_four_solver_20261024'
reports={p.parent.name:json.loads(p.read_text()) for p in run.glob('*/metrics.json')}
two=reports['final_micro2_threads32']['median_update_seconds_excluding_first']
three=reports['final_micro3_threads32']['median_update_seconds_excluding_first']
full=(two+three)*1000/60
summary={'schedule_minutes':full,'micro2_seconds':two,'micro3_seconds':three,
         'note':'Full-size storage and CFR operations; replicated pilot leaf values, not policy training.',
         'trials':{name:{'config':r['config'],'median_seconds':r['median_update_seconds_excluding_first'],
                        'gpu_peak_gib':r['gpu_peak_reserved_gib'],
                        'projected_minutes':r['projected_2000_2x_then_3x_minutes']}
                   for name,r in reports.items() if 'config' in r}}
(ROOT/'docs/figures/cfr69_p2_four_solver_20261024.json').write_text(json.dumps(summary,indent=2))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'figure.facecolor':'#f8fafc','axes.facecolor':'#f8fafc'})
fig,ax=plt.subplots(1,2,figsize=(11.8,4.7),gridspec_kw={'width_ratios':[1.25,1]})
labels=['Initial implementation','Larger internal batches','Cached opponent policies','Final batching + CPU access']
times=[reports[k]['projected_2000_2x_then_3x_minutes'] for k in
       ('menu11','reference_parent_524288','cached_parent_524288')]+[full]
bars=ax[0].barh(labels,times,color=['#cbd5e1','#94a3b8','#38bdf8','#0284c7'])
ax[0].bar_label(bars,labels=[f'{x:.1f} min' for x in times],padding=4)
ax[0].invert_yaxis();ax[0].set(xlim=(0,190),xlabel='Projected 2,000-update schedule (minutes)',
                              title='Same deal budget, eleven menu options')
threads=[20,32,64]
seconds=[reports[f'final_micro3_threads{t}']['median_update_seconds_excluding_first'] for t in threads]
bars=ax[1].bar([str(t) for t in threads],seconds,color=['#94a3b8','#0284c7','#94a3b8'],width=.65)
ax[1].bar_label(bars,labels=[f'{x:.3f} s' for x in seconds],padding=4)
ax[1].set(ylim=(0,1.35),xlabel='Native CPU gather threads',ylabel='Seconds per update (three microbatches)',
          title='32 threads helped; 64 did not')
for i,a in enumerate(ax):
    a.set_axisbelow(True);a.grid(axis='x' if i==0 else 'y',alpha=.15)
fig.suptitle('Four-action P2: complete CFR+ update benchmark on one RTX 5090',fontsize=14,weight='bold',y=1.02)
fig.text(.01,-.035,'32,768 deals per microbatch; 1,000 updates × 2 microbatches + 1,000 × 3.\n'
         'Full table dimensions, replicated pilot values. Projections from short runs; excludes continuation building and full-run checkpointing.',
         fontsize=9,color='#475569')
fig.tight_layout()
dest=ROOT/'docs/figures/cfr69_p2_four_solver_20261024.png'
fig.savefig(dest,dpi=180,bbox_inches='tight');print(dest)
