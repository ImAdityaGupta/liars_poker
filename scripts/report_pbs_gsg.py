"""Refresh the small GSG report bundle; never include policy arrays or caches."""
import argparse,json,tarfile,time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path('artifacts/pbs_gsg_20261118')
DOC=Path('docs/experiments/showdown_rank6/2026-11-18_16-40-00_grow_solve_grow_all_block_roots.md')
FIG=Path('docs/figures/pbs_gsg_20261118.png')

def main():
    r=json.loads((OUT/'results.json').read_text());s=json.loads((OUT/'status.json').read_text())
    prefix=DOC.read_text(encoding='utf8').split('<!-- live-gsg -->')[0].rstrip()
    lines=['','<!-- live-gsg -->','## Live whole-game results','',
        f"{r['completed']} / {r['total']} scores complete. Latest stage: `{s['kind']}` at {s['utc']}.",'',
        '| Opponent | P1 wins [95% CI] | P2 wins [95% CI] |','|---|---|---|']
    def cell(z):
        if not z:return 'Pending'
        ci=z['ci95'];return f"{z['win_percent']:.3f}% "+(f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else '[pending]')+f"; n={z['n']}"
    for op,z in r['scores'].items():lines.append(f"| {op} | {cell(z['0'])} | {cell(z['1'])} |")
    lines+=['','Candidate win rates. Fixed opponents, not fresh own-D1 exploitability. Interim intervals are descriptive. During opening processing, completed games are an early-ending subset and must not be interpreted as strength estimates.',
        '','![GSG individual seat scores](../../figures/pbs_gsg_20261118.png)','']
    DOC.write_text(prefix+'\n'+'\n'.join(lines),encoding='utf8')
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),constrained_layout=True)
    for seat,ax in enumerate(axes):
        for op,z in r['curves'].items():
            points=z[str(seat)]
            if not points:continue
            x=[v['n'] for v in points];y=[v['win_percent'] for v in points]
            ax.plot(x,y,label=op,linewidth=2)
            ax.fill_between(x,[v['ci95'][0] for v in points],[v['ci95'][1] for v in points],alpha=.12)
        ax.axhline(50,color='gray',linestyle='--',linewidth=1)
        ax.set(title=f'GSG as P{seat+1}',xlabel='Completed public trajectories',ylabel='Win rate (%)')
        ax.minorticks_on();ax.grid(alpha=.3);ax.grid(which='minor',alpha=.12)
        if ax.get_legend_handles_labels()[0]:ax.legend()
    fig.suptitle('All-root GSG · whole-block commitment · fixed-opponent evaluation')
    FIG.parent.mkdir(exist_ok=True);fig.savefig(FIG,dpi=170);plt.close(fig)
    tmp=OUT/'live_report.tmp.tar.gz'
    with tarfile.open(tmp,'w:gz') as tar:
        for path in (DOC,FIG,OUT/'status.json',OUT/'results.json',OUT/'manifest.json',OUT/'opening_probe.json'):
            if path.exists():tar.add(path,arcname=str(path).replace('\\','/'))
    tmp.replace(OUT/'live_report.tar.gz')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');a=p.parse_args()
    while True:
        if (OUT/'results.json').exists():
            main()
            if json.loads((OUT/'status.json').read_text()).get('kind')=='complete':break
        if not a.watch:break
        time.sleep(60)
