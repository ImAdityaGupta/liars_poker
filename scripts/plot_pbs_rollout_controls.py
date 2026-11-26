"""Standalone figures and compact table from independent confirmation results."""
import json,argparse,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


def main(a):
    data=json.loads(Path(a.results).read_text());rows=data['confirmation'];names=list(rows)
    labels=[x.replace('existing_frozen','Existing coefficients').replace('existing_refit','Refitted coefficients').replace('raw','Hand-integrated raw').replace('rollout_','Rollout ').replace('combined_','Combined ') for x in names]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(15,max(5.4,len(names)*.45+1.4)),sharey=True)
    y=np.arange(len(names))
    for s,ax in enumerate(axes):
        points=[rows[n]['seats'][s] if s<2 else {'win_percent':rows[n]['balanced_win_percent'],'ci95':rows[n]['balanced_ci95']} for n in names]
        mean=np.array([p['win_percent'] for p in points]);ci=np.array([p['ci95'] for p in points])
        ax.errorbar(mean,y,xerr=np.stack((mean-ci[:,0],ci[:,1]-mean)),fmt='o',capsize=3,color=['#2373ad','#b05c17','#228169'][s])
        ax.axvline(50,color='#777777',lw=.8,ls='--');ax.set_xlabel('Win rate against hybrid74k (%)')
        ax.set_title(['P1','P2','Balanced across seats'][s]);ax.set_yticks(y,labels)
        ax.xaxis.set_major_locator(MultipleLocator(1));ax.xaxis.set_minor_locator(MultipleLocator(.25));ax.grid(axis='x',which='major',alpha=.3);ax.grid(axis='x',which='minor',alpha=.12)
    axes[0].invert_yaxis()
    fig.suptitle(f"Frozen B round {data['manifest']['round']}: same games, different scoring controls\n{data['confirmation_games_per_seat']} independent trajectories per seat; coefficients fitted on separate pilot",fontsize=13)
    fig.tight_layout(rect=(0,0,1,.9));dest=Path(a.figure);dest.parent.mkdir(exist_ok=True,parents=True);fig.savefig(dest,dpi=180);plt.close(fig)
    table=[]
    for n in names:
        r=rows[n]
        def ci(s):return f"{s['win_percent']:.3f}% [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"
        table.append('|'+n+'|'+ci(r['seats'][0])+'|'+ci(r['seats'][1])+'|'+f"{r['balanced_win_percent']:.3f}% ±{r['balanced_half_width_pp']:.3f}pp"+'|'+f"{r.get('variance_ratio_vs_existing',float('nan')):.2f}x"+'|')
    Path(a.table).write_text('\n'.join(table)+'\n',encoding='utf-8')
    print(json.dumps(dict(figure=str(dest),table=a.table,complete=data.get('complete',False))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',required=True)
    p.add_argument('--figure',default='docs/figures/pbs55_rollout_controls_20261110.png')
    p.add_argument('--table',default='artifacts/pbs_rollout_control_table_20261110.md');main(p.parse_args())
