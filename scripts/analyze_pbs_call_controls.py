"""Summarize completed or partial controlled depth scores without GPU work."""
import argparse
import json
from pathlib import Path
import numpy as np


def summary(y):
    y=np.asarray(y,dtype=np.float64);n=y.shape[1]
    mean=100*y.mean(1);se=100*y.std(1,ddof=1)/np.sqrt(n)
    half=1.96*np.sqrt(np.square(se).sum())/2
    return dict(n=n,per_seat=mean.tolist(),seat_half_width_pp=(1.96*se).tolist(),
                balanced=float(mean.mean()),balanced_half_width_pp=float(half))


def main(out, plot=False):
    report={};adjusted={}
    for depth in (2,4):
        file=out/f'confirmation_depth{depth}.json'
        if not file.exists():file=out/f'partial_confirmation_depth{depth}.json'
        if not file.exists():continue
        record=json.loads(file.read_text());coef=json.loads((out/f'coefficients_depth{depth}.json').read_text())['coefficients']
        raw=np.asarray(record['scores']);z=np.asarray(record['controls'])[:,:,-1]
        fixed=raw+np.asarray(coef)[:,None]*z
        report[f'depth{depth}']=dict(raw=summary(raw),controlled=summary(fixed),
            variance_reduction=float(raw.var(1,ddof=1).sum()/fixed.var(1,ddof=1).sum()),
            seconds=record['seconds'])
        adjusted[depth]=fixed
    if len(adjusted)==2:
        n=min(v.shape[1] for v in adjusted.values())
        report['paired_difference']=summary(adjusted[4][:,:n]-adjusted[2][:,:n])
    (out/'precision_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if plot and len(adjusted)==2:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
        fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
        x=np.arange(3);names=['P1','P2','Balanced']
        for depth,shift,color in [(2,-.12,'#47799e'),(4,.12,'#19947b')]:
            row=report[f'depth{depth}']
            s=row['controlled'];raw=row['raw']
            means=s['per_seat']+[s['balanced']]
            errors=s['seat_half_width_pp']+[s['balanced_half_width_pp']]
            axes[0].errorbar(x+shift,means,yerr=errors,fmt='o',capsize=4,color=color,label=f'{depth} plies')
            for j,(key,alpha) in enumerate([('raw',.35),('controlled',1)]):
                ss=row[key];yy=ss['seat_half_width_pp']+[ss['balanced_half_width_pp']]
                axes[1].bar(x+(depth-3)*.2+(j-.5)*.17,yy,width=.16,color=color,alpha=alpha,
                            label=f'{depth} plies '+('raw' if key=='raw' else 'controlled'))
        s=report['paired_difference']
        axes[2].errorbar(x,s['per_seat']+[s['balanced']],yerr=s['seat_half_width_pp']+[s['balanced_half_width_pp']],fmt='o',capsize=4,color='#805b9b')
        axes[0].axhline(50,color='#999',ls='--',lw=1)
        axes[2].axhline(0,color='#999',ls='--',lw=1)
        axes[0].set(title='Controlled win rates',ylabel='Win rate vs hybrid152k (%)')
        axes[1].set(title='Same trajectories, narrower intervals',ylabel='95% CI half-width (percentage points)')
        axes[2].set(title='Paired four-minus-two difference',ylabel='Gain (percentage points)')
        for ax in axes:ax.set_xticks(x,names);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        axes[0].legend();axes[1].legend(fontsize=8)
        fig.suptitle('Fixed CALL leaves: action control variates affect scoring only')
        fig.savefig(out/'precision.png',dpi=170)
        lines=['# CALL-leaf control-variate precision results','',
               'Fixed-opponent head-to-head; not exploitability. Independent calibration; 95% sampling intervals.','',
               '| Depth | Trajectories/seat | Balanced win rate | Raw CI half-width | Controlled CI half-width | Variance reduction |',
               '|---|---:|---:|---:|---:|---:|']
        for depth in (2,4):
            r=report[f'depth{depth}'];s=r['controlled']
            lines.append(f"| {depth} | {s['n']} | {s['balanced']:.3f}% | {r['raw']['balanced_half_width_pp']:.3f}pp | {s['balanced_half_width_pp']:.3f}pp | {r['variance_reduction']:.2f}x |")
        lines+=['','![Scores and CI improvement](precision.png)','',
                'See results.json and replay_parity.json for numerical replay checks and all per-seat results.']
        (out/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--plot',action='store_true')
    a=p.parse_args();main(Path(a.out),a.plot)
