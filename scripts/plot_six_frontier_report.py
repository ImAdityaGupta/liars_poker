"""Regenerate the study's small scientific figures from verified local reports."""
from pathlib import Path
import json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'artifacts/pbs_six_frontier_20261201/reports'
FIG=ROOT/'docs/figures';FIG.mkdir(parents=True,exist_ok=True)

def main():
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained',sharey=True)
    colors=['#2762b4','#bb5b28','#348066'];labels=[]
    for j,prefix in enumerate(('p6','refit100','refit200')):
        for col,panel in enumerate(('N0','N2')):
            for seat in (0,1):
                p=DATA/f'exact/{prefix}/{panel}/p{seat}/score.json'
                if not p.exists():continue
                r=json.loads(p.read_text());v=r['win_percent'];lo,hi=r['ci95'];x=seat+(j-1)*.14
                axes[col].errorbar(x,v,yerr=[[v-lo],[hi-v]],fmt='o',capsize=5,color=colors[j],
                    label=('Source2580' if j==0 else f'Refit +{100*j} updates') if seat==0 else None)
                axes[col].annotate(f'{v:.2f}%\nn={r["n"]}',(x,v),xytext=(5,8),textcoords='offset points',fontsize=8)
    for ax,title in zip(axes,('Own depth-one attacker','Min-raise twice, then own D1')):
        ax.axhline(50,color='#6f7781',ls='--',lw=1);ax.set_title(title)
        ax.set_xticks([0,1],['Six-ply policy as P1','Six-ply policy as P2']);ax.set_xlim(-.4,1.4)
        ax.minorticks_on();ax.grid(axis='y',which='major',alpha=.28);ax.grid(axis='y',which='minor',alpha=.1)
        ax.legend(loc='best',fontsize=8)
    axes[0].set_ylabel('Policy win rate (%) — point estimate and 95% interval')
    fig.suptitle('Frozen six-ply average: exact opening contribution + sampled residual')
    fig.savefig(FIG/'pbs_six_frontier_scores_20261201.png',dpi=180);plt.close(fig)
    refs=[]
    for panel in ('H152','2x2_50'):
        paths=[DATA/f'exact/p6/{panel}/p{s}/score.json' for s in (0,1)]
        if all(p.exists() for p in paths):refs.append((panel,[json.loads(p.read_text()) for p in paths]))
    if refs:
        fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained')
        for x,(panel,seats) in enumerate(refs):
            mean=sum(r['win_percent'] for r in seats)/2
            half=math.hypot(*[(r['ci95'][1]-r['ci95'][0])/2 for r in seats])/2
            values=[(r['win_percent'],r['ci95']) for r in seats]+[(mean,[mean-half,mean+half])]
            for j,(value,ci) in enumerate(values):
                at=x+(j-1)*.2
                ax.errorbar(at,value,yerr=[[value-ci[0]],[ci[1]-value]],fmt='o',capsize=5,
                    color=('#2762b4','#b66d24','#348066')[j],
                    label=('Six-ply as P1','Six-ply as P2','Seat-balanced')[j] if x==0 else None)
                ax.annotate(f'{value:.2f}%',(at,value),xytext=(0,9),textcoords='offset points',
                    ha='center',fontsize=9)
        ax.axhline(50,color='#777',ls='--',lw=1)
        ax.set_xticks(range(len(refs)),[f'{name}\nresidual paths: {seats[0]["n"]} / {seats[1]["n"]}' for name,seats in refs])
        ax.set_xlim(-.5,len(refs)-.5)
        ax.set_xlabel('Frozen opponent; independent residual trajectories in each seat')
        ax.set_ylabel('Six-ply source2580 win rate (%) with 95% interval')
        ax.set_title('Frozen six-ply average versus historical references\nExact opening + hand integration + action/start controls')
        ax.minorticks_on();ax.grid(axis='y',which='major',alpha=.25)
        ax.grid(axis='y',which='minor',alpha=.1);ax.legend(loc='best',fontsize=9)
        fig.savefig(FIG/'pbs_six_frontier_references_20261201.png',dpi=180);plt.close(fig)
    fixed=[]
    for prefix,label in (('refit100','Refit +100'),('refit200','Refit +200')):
        for seat in (0,1):
            p=DATA/f'exact/{prefix}/source2580/p{seat}/score.json'
            if p.exists():fixed.append((label,seat,json.loads(p.read_text())))
    if fixed:
        fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
        for label,seat,r in fixed:
            y=r['win_percent'];lo,hi=r['ci95'];x=seat+(-.08 if label.endswith('100') else .08)
            ax.errorbar(x,y,yerr=[[y-lo],[hi-y]],fmt='o',capsize=5,color='#3876ae' if label.endswith('200') else '#d18b35',
                label=label if seat==0 else None)
            ax.annotate(f'{y:.2f}% (n={r["n"]})',(x,y),xytext=(6,8),textcoords='offset points')
        ax.axhline(50,color='#777',ls='--',lw=1)
        ax.set_xticks([0,1],['Refitted policy as P1','Refitted policy as P2']);ax.set_xlim(-.4,1.5)
        ax.set_ylabel('Win rate against saved source2580 (%) and 95% interval')
        ax.set_title('Frozen refit branch versus source2580\nExact opening + n sampled residual trajectories per seat')
        ax.minorticks_on();ax.grid(axis='y',which='major',alpha=.25)
        ax.grid(axis='y',which='minor',alpha=.1);ax.legend()
        fig.savefig(FIG/'pbs_six_frontier_pairwise_20261201.png',dpi=180);plt.close(fig)
    reports=[]
    for kind in ('warm','fresh','warm_originals'):
        p=DATA/f'fits/e65536_u512_{kind}/report.json'
        if p.exists():reports.append((kind,json.loads(p.read_text())))
    if reports:
        fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        names={'warm':'Warm + augmented','fresh':'Fresh experts + augmented','warm_originals':'Warm, originals only'}
        for index,(kind,r) in enumerate(reports):
            cc=[v['claim'] for v in r['claims']]
            baseline=np.array([v['baseline']['weighted_rmse'] for v in r['claims']]);fitted=np.array([v['selected']['weighted_rmse'] for v in r['claims']])
            if index==0:axes[0].plot(cc,baseline,'--',color='#555',label='Original frozen bank',alpha=.7)
            axes[0].plot(cc,fitted,'o-',label=names[kind],ms=3)
            axes[1].plot(cc,100*(1-fitted/np.maximum(baseline,1e-15)),'o-',label=names[kind],ms=3)
        axes[0].set_ylabel('Posterior-weighted value RMSE (utility units)');axes[1].set_ylabel('Held-out RMSE reduction (%)')
        for ax in axes:
            ax.set_xlabel('Latest claim index (zero-based)');ax.minorticks_on();ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle('Matrix refitting — untouched-history validation, used for selection')
        fig.savefig(FIG/'pbs_six_frontier_fits_20261201.png',dpi=180);plt.close(fig)
    hp=DATA/'holdout/result.json'
    if hp.exists():
        r=json.loads(hp.read_text());a=r['metrics']['posterior_rmse'];b=r['secondary_comparisons']['originals_only_vs_original']
        fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
        names=['Original bank','Refit + augmented','Refit originals only']
        vv=[a['original'],a['refitted'],b['right_rmse']]
        axes[0].bar(range(3),vv,color=['#818a97','#3876ae','#c68b36'])
        for i,v in enumerate(vv):axes[0].text(i,v+.003,f'{v:.4f}',ha='center')
        axes[0].set_xticks(range(3),names,rotation=15);axes[0].set_ylim(0,max(vv)*1.17)
        axes[0].set_ylabel('Posterior-weighted RMSE (utility units)')
        for i,(label,v,ci) in enumerate([('Augmented vs original',a['reduction_percent'],a['bootstrap_reduction_ci95']),
            ('Originals only vs original',b['reduction_percent'],b['bootstrap_reduction_ci95'])]):
            axes[1].errorbar(i,v,yerr=[[v-ci[0]],[ci[1]-v]],fmt='o',capsize=5,color=['#3876ae','#c68b36'][i])
            axes[1].annotate(f'{v:.2f}%',(i,v),xytext=(7,4),textcoords='offset points')
        axes[1].set_xticks([0,1],['Augmented','Originals only']);axes[1].set_xlim(-.4,1.5)
        axes[1].axhline(0,color='#777',ls='--');axes[1].set_ylabel('RMSE reduction vs original (%)\n95% bootstrap interval')
        for ax in axes:ax.minorticks_on();ax.grid(axis='y',which='major',alpha=.2)
        fig.suptitle('Independent new-history test: 256 draws / 253 distinct PBSs\nPrediction of fresh search targets, not a playing-strength test')
        fig.savefig(FIG/'pbs_six_frontier_holdout_20261201.png',dpi=180);plt.close(fig)
    sp=DATA/'stronger_teacher/report.json'
    if sp.exists():
        rows=json.loads(sp.read_text());xx=np.arange(len(rows))
        fig,ax=plt.subplots(figsize=(10,4.7),layout='constrained')
        for key,label,color,style in (
            ('rmse_from_saved_64k','Change in teacher labels: 64k/512 to 256k/1024','#c28532','o-'),
            ('original_rmse','Original matrix error against larger teacher','#7b8490','s--'),
            ('refitted_rmse','Refitted matrix error against larger teacher','#2762b4','s-')):
            ax.plot(xx,[r['steps'][-1][key] for r in rows],style,color=color,label=label)
        ax.set_yscale('log');ax.set_xticks(xx,[f'{r["last"]}\n(n={r["rows"]})' for r in rows])
        ax.set_xlabel('Latest claim index (zero-based); PBS count in each group')
        ax.set_ylabel('Posterior-weighted value RMSE (utility units, log scale)')
        ax.set_title('Teacher-budget sensitivity on 17 held-out PBSs\nStratified diagnostic; same original M leaves, not an exact-value oracle')
        ax.grid(axis='y',which='major',alpha=.3);ax.grid(axis='y',which='minor',alpha=.12);ax.legend(fontsize=8)
        fig.savefig(FIG/'pbs_six_frontier_teacher_20261201.png',dpi=180);plt.close(fig)
    rp=DATA/'refit_test/result.json'
    if rp.exists():
        rr=json.loads(rp.read_text());a=rr['metrics']['posterior_rmse'];b=rr['secondary_comparisons']['originals_only_vs_original']
        fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
        vv=[a['original'],a['refitted'],b['right_rmse']]
        axes[0].bar(range(3),vv,color=['#818a97','#3876ae','#c68b36'])
        for i,v in enumerate(vv):axes[0].text(i,v+.003,f'{v:.4f}',ha='center')
        axes[0].set_xticks(range(3),['Original bank','Refit + augmented','Refit originals only'],rotation=15)
        axes[0].set_ylim(0,max(vv)*1.18);axes[0].set_ylabel('Posterior-weighted RMSE (utility units)')
        for i,v in enumerate((a,b)):
            y=v['reduction_percent'];ci=v['bootstrap_reduction_ci95']
            axes[1].errorbar(i,y,yerr=[[y-ci[0]],[ci[1]-y]],fmt='o',capsize=5,color=['#3876ae','#c68b36'][i])
            axes[1].annotate(f'{y:.2f}%',(i,y),xytext=(7,4),textcoords='offset points')
        axes[1].set_xticks([0,1],['Augmented','Originals only']);axes[1].set_xlim(-.4,1.5)
        axes[1].axhline(0,color='#777',ls='--');axes[1].set_ylabel('RMSE reduction vs original (%)\n95% bootstrap interval')
        for ax in axes:ax.grid(axis='y',alpha=.2)
        fig.suptitle(f'Prediction on the refitted policy\'s actual frontiers: {rr["draws"]} draws / {rr["unique"]} PBSs\nFresh labels; no refitting or test-based model selection')
        fig.savefig(FIG/'pbs_six_frontier_refit_distribution_20261201.png',dpi=180);plt.close(fig)
    p=DATA/'data_profile.json'
    if p.exists():
        r=json.loads(p.read_text());cc=[q['last'] for q in r['claims']]
        total=sum(r['source_claim_visits'].values())
        visits=[100*r['source_claim_visits'].get(str(c),0)/total for c in cc]
        train=np.array([q['original_train'] for q in r['claims']]);valid=np.array([q['original_valid'] for q in r['claims']])
        aug=np.array([q['augmented'] for q in r['claims']])
        fig,axes=plt.subplots(2,1,figsize=(11,6),layout='constrained',sharex=True)
        axes[0].bar(cc,visits,color='#617d9c');axes[0].set_ylabel('Share of actual frontier visits (%)')
        axes[1].bar(cc,train,label='Original training',color='#2762b4')
        axes[1].bar(cc,aug,bottom=train,label='Augmented training',color='#80a7d2')
        axes[1].bar(cc,valid,bottom=train+aug,label='Untouched validation',color='#c48137')
        axes[1].set_ylabel('Distinct PBS labels requested');axes[1].set_xlabel('Latest claim index (zero-based)')
        axes[1].legend(fontsize=8,ncols=3)
        for ax in axes:
            for boundary in (11.5,26.5,32.5,62.5):ax.axvline(boundary,color='#777',lw=.7,ls=':')
            ax.set_xlim(6.5,68.5);ax.set_xticks(range(10,70,5));ax.grid(axis='y',alpha=.18)
        axes[0].set_title('Actual six-ply policy frontiers and the selected fitting dataset')
        fig.savefig(FIG/'pbs_six_frontier_coverage_20261201.png',dpi=180);plt.close(fig)
    for path in DATA.glob('branches/*/training.jsonl'):
        rows=[json.loads(line) for line in path.read_text().splitlines() if line]
        initial=path.with_name('initial.json')
        if initial.exists():rows.insert(0,json.loads(initial.read_text()))
        if not rows:continue
        fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
        for ax,category in zip(axes,('RankHigh','Pair')):
            for name,style in (('current','-'),('average','--')):
                ax.plot([r['added_updates'] for r in rows],
                    [r[name]['categories'][category] for r in rows],style,label=name.title())
            ax.set_title(category);ax.set_xlabel('Additional CFR+ updates after checkpoint2580')
            ax.set_ylabel('Opening probability (%)');ax.minorticks_on();ax.grid(alpha=.25);ax.legend()
        fig.suptitle('Refitted continuation bank: retained regrets and continued linear average')
        fig.savefig(FIG/'pbs_six_frontier_branch_20261201.png',dpi=180);plt.close(fig)
    print('Updated six-ply frontier figures.')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--live',action='store_true');args=parser.parse_args()
    if args.live:DATA=ROOT/'artifacts/pbs_six_frontier_20261201'
    main()
