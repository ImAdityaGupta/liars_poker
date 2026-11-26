"""Local report emphasizing each policy's individual P1/P2 win rates."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1];out=root/'artifacts/pbs_call_depth_eval_20261115'
path=out/'games_depth4.json';complete=path.exists()
if not complete:path=out/'partial_before_fast.json'
four=json.loads(path.read_text());n=len(four['scores'][0])
two=json.loads((root/'artifacts/pbs_call_precision_20261114/games_call_512.json').read_text())
a=np.asarray(four['scores']);b=np.asarray(two['scores'])[:,:n]
def summary(v):
    means=100*v.mean(1);ses=100*v.std(1,ddof=1)/np.sqrt(v.shape[1])
    m=np.r_[means,means.mean()];se=np.r_[ses,np.linalg.norm(ses)/2]
    return dict(means=m.tolist(),ci95=np.stack((m-1.96*se,m+1.96*se),1).tolist(),se=se.tolist())
r=dict(complete=complete,n_per_seat=n,two=summary(b),four=summary(a),paired=summary(a-b))
events=out/'events.jsonl'
if complete and events.exists():
    rows=[json.loads(line) for line in events.read_text().splitlines()]
    done=[v for v in rows if v.get('kind')=='claim_order_search']
    r['later_work']={label:dict(pbs_queries=sum(v['queries'] for v in done if lo<=v['last']<hi),
        seconds=sum(v['search_seconds'] for v in done if lo<=v['last']<hi))
        for label,lo,hi in [('claim_index_0_19',0,20),('claim_index_20_39',20,40),('claim_index_40_68',40,69)]}
    r['timing_note']='Later work includes engine setup and streamed gameplay callbacks. Total wall time includes the probe pause and rebuilt opening. Saved two-ply timing belongs to 1024/seat, not the reused 256-score prefix.'
control_path=root/'artifacts/pbs_call_controls_20261115/results.json'
controlled=json.loads(control_path.read_text()) if control_path.exists() else {}
display=[]
for depth,key in [(2,'two'),(4,'four')]:
    selected=controlled.get(f'depth{depth}',{}).get('primary_calibrated_4096')
    display.append(dict(depth=depth,controlled=selected is not None,
        means=selected['per_seat'] if selected else r[key]['means'][:2],
        ci95=selected['seat_ci95'] if selected else r[key]['ci95'][:2],
        n=selected['trajectories_per_seat'] if selected else n))
r['main_figure']=display
(out/'analysis.json').write_text(json.dumps(r,indent=2))
print(json.dumps(dict(main_figure=display),indent=2))

from matplotlib.ticker import MultipleLocator,PercentFormatter
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.titleweight':'bold'})
fig,axes=plt.subplots(1,2,figsize=(12.5,4.7),sharex=True,sharey=True)
fig.subplots_adjust(left=.14,right=.98,bottom=.22,top=.72,wspace=.13)
low=min(ci[0] for row in display for ci in row['ci95'])
high=max(ci[1] for row in display for ci in row['ci95'])
lower=np.floor((min(low,50)-.6)/2)*2;upper=np.ceil((max(high,50)+.6)/2)*2
labels=[f"{row['depth']} free plies\n"+('Action controls' if row['controlled'] else 'Raw estimate') for row in display]
for seat,ax in enumerate(axes):
    for row,y,color in zip(display,[1,0],['#3b739e','#148a79']):
        mean=row['means'][seat];lo,hi=row['ci95'][seat]
        ax.errorbar(mean,y,xerr=np.array([[mean-lo],[hi-mean]]),fmt='o',ms=8,
            capsize=6,elinewidth=2.4,color=color,mfc=color if row['controlled'] else 'white',mew=1.7)
        ax.text(mean,y-.24,f'{mean:.2f}%  [{lo:.2f}, {hi:.2f}]',ha='center',va='center',fontsize=11,color=color)
    ax.axvline(50,color='#929aa3',ls='--',lw=1)
    ax.set(xlim=(lower,upper),ylim=(-.5,1.4),xlabel='Policy win rate vs hybrid152k',
           title=('As P1 · playing first' if seat==0 else 'As P2 · playing second'))
    ax.set_yticks([1,0],labels);ax.tick_params(axis='y',length=0,pad=12)
    ax.xaxis.set_major_locator(MultipleLocator(2));ax.xaxis.set_minor_locator(MultipleLocator(.5))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
    ax.grid(axis='x',which='major',color='#d9dfe4',lw=.8)
    ax.grid(axis='x',which='minor',color='#edf0f3',lw=.5);ax.set_axisbelow(True)
fig.suptitle('CALL-leaf search: individual win rates',fontsize=17,fontweight='bold',y=.96)
fig.text(.5,.87,'5v5 · 69 claims · 512 CFR+ updates · 256 trajectories per seat · bars show 95% CIs',ha='center',fontsize=11,color='#505965')
pending=[str(row['depth']) for row in display if not row['controlled']]
note=('Four-ply controlled rescore is running; its plotted result is the completed raw estimate.'
      if pending==['4'] else 'Action controls affect the score estimator, not the policy being played.')
fig.text(.5,.08,note,ha='center',fontsize=10,color='#505965')
fig.savefig(root/'docs/figures/pbs_call_depth_20261115.png',dpi=180)
