"""Small portable report bundle; never exports banks, policies or query caches."""
import argparse,json,tarfile
from pathlib import Path

ROOT=Path('artifacts/pbs_own_d1_20261119')
REPORT=Path('docs/experiments/showdown_rank6/2026-11-19_04-00-00_own_d1_search_policy_campaign.md')
FIGURE=Path('docs/figures/pbs_own_d1_20261119.png')

def main(a):
    files=[REPORT]
    optimization_report=REPORT.with_name('2026-11-19_14-36-00_own_d1_evaluator_optimization.md')
    if optimization_report.exists():files.append(optimization_report)
    result=ROOT/'results.json'
    if result.exists() or not FIGURE.exists():
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator,AutoMinorLocator
        r=json.loads(result.read_text()) if result.exists() else {'curves':{}}
        fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
        colors={'HALF0':'#2875b4','GSG':'#db6429','A011':'#33835b'}
        for seat,ax in enumerate(axes):
            for tag,z in r.get('curves',{}).items():
                points=z.get(str(seat),[])
                if not points:continue
                x=[v['n'] for v in points];y=[v['win_percent'] for v in points]
                ax.plot(x,y,label=tag,color=colors[tag],lw=2)
                ax.fill_between(x,[v['ci95'][0] for v in points],[v['ci95'][1] for v in points],color=colors[tag],alpha=.14)
            ax.axhline(50,color='#777777',ls=':',lw=1)
            ax.set(title=f'Defender P{seat+1} vs its own D1',xlabel='Independent public trajectories in this seat',ylabel='Defender win rate (%)')
            ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=7));ax.xaxis.set_minor_locator(AutoMinorLocator(2));ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.grid(alpha=.3);ax.grid(which='minor',alpha=.12);ax.set_axisbelow(True)
            if ax.lines and len(ax.lines)>1:ax.legend()
            else:ax.text(.5,.7,'Opening setup: scores pending',ha='center',transform=ax.transAxes)
        fig.suptitle('Frozen policies · cumulative estimates and nominal 95% sampling intervals')
        FIGURE.parent.mkdir(parents=True,exist_ok=True);fig.savefig(FIGURE,dpi=160);plt.close(fig)
    if FIGURE.exists():files.append(FIGURE)
    for name in ('status.json','results.json','manifest.json','benchmarks.json','benchmarks_all_measured.json',
                 'gpu_validation.json','launch_receipt.json','failures.json','full_budget_batch_parity.json',
                 'batch_selection.json','preservation_status.json','optimization_status.json',
                 'preserved_openings/manifest.json','optimization/deployment.json',
                 'optimization/fast_query_gate.json'):
        path=ROOT/name
        if path.exists():files.append(path)
    bundle=ROOT/'live_report.tar.gz';tmp=bundle.with_suffix('.tmp')
    with tarfile.open(tmp,'w:gz') as archive:
        for path in files:archive.add(path,arcname=path.as_posix())
    tmp.replace(bundle);print(json.dumps(dict(path=str(bundle),bytes=bundle.stat().st_size,files=len(files))))

if __name__=='__main__':
    p=argparse.ArgumentParser();main(p.parse_args())
