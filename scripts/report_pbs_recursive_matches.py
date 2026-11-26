"""Publish compact-search individual scores and paired differences; CPU only."""
import json
from pathlib import Path
import sys
import tarfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path('artifacts/pbs_recursive_matches_20261118')
DOC=Path('docs/experiments/showdown_rank6/2026-11-18_13-30-00_compact_recursive_whole_game_comparison.md')
FIG=Path('docs/figures/pbs_recursive_matches_20261118.png')
TAGS=['N006','HALF2','HALF4','CG246','CG46']
LABELS=['N006','HALF0 2 ply','HALF0 4 ply','Compact 2/4/6','Compact 4/6']
COLORS=['#788a9d','#2b9e7f','#d49135','#367fd0','#a361bd']


def cell(z,field='win_percent'):
    if not z:return 'Pending'
    ci=z['ci95'];bounds='pending' if ci is None else f'{ci[0]:.3f}, {ci[1]:.3f}'
    return f"{z[field]:.3f}% [{bounds}] (n={z['n']})"


def run():
    data=json.loads((OUT/'results.json').read_text())
    text='## Live results\n\n'
    text+=f"{data['completed']} / {data['total']} scheduled arm/seat/trajectory records complete, including reused N006 records.\n\n"
    text+='**Individual defender win rates**, with fixed unit reply control and descriptive 95% Monte Carlo intervals. '
    text+='HALF2/HALF4 rows reuse older scores and may contain fewer trajectories. Paired comparisons below use only matched indices.\n\n'
    text+='| Suffix after the shared opening | P1 wins [95% CI] | P2 wins [95% CI] | Equal-seat mean [95% CI] |\n|---|---|---|---|\n'
    for tag,label in zip(TAGS,LABELS):
        cells=[cell(data[s]['individual'].get(tag)) for s in ('p1','p2')]
        z=data['balanced'].get(tag)
        avg='Pending' if z is None else f"{z['win_percent']:.3f}% [{z['ci95'][0]:.3f}, {z['ci95'][1]:.3f}]"
        text+='| '+label+' | '+' | '.join(cells+[avg])+' |\n'
    text+='\n![Individual scores and matched differences](../../figures/pbs_recursive_matches_20261118.png)\n\n'
    text+='### Paired differences\n\nThese differences are in **percentage points**. They supplement the individual scores above.\n\n'
    text+='| Candidate minus reference | Seat | Matched N | Change [95% CI], pp |\n|---|---|---|---|\n'
    for seat in ('p1','p2'):
        for name,z in data['paired_comparisons'][seat].items():
            ci=z['ci95'];bounds='pending' if ci is None else f'{ci[0]:+.3f}, {ci[1]:+.3f}'
            text+=f"| {name} | {seat.upper()} | {z['n']} | {z['gain_pp']:+.3f} [{bounds}] |\n"
    text+='\n### Coverage and computation\n\n| Variant | Seat | N | Streams reaching a suffix solve | New wall seconds |\n|---|---|---|---|---|\n'
    for seat in ('p1','p2'):
        for tag,z in data[seat]['individual'].items():
            text+=f"| {tag} | {seat.upper()} | {z['n']} | {z['suffix_streams']} | {z['new_seconds']:.1f} |\n"
    text+='\nThe scoring joint over both hands is used only by the evaluator and its variance-reduction baseline. '
    text+='It is never passed to either policy or the attacker. The attacker remains D1(N006), so these scores do not establish own-D1 exploitability.\n'
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for seat in (0,1):
        for i,(tag,color) in enumerate(zip(TAGS,COLORS)):
            z=data[f'p{seat+1}']['individual'].get(tag)
            if z is None:continue
            ci=z['ci95'];v=z['win_percent'];err=None if ci is None else [[v-ci[0]],[ci[1]-v]]
            axes[0,seat].errorbar(i,v,yerr=err,fmt='o',color=color,capsize=4)
            axes[0,seat].annotate(f'{v:.2f}%\nn={z["n"]}',(i,v),xytext=(5,5),textcoords='offset points',fontsize=8)
        axes[0,seat].set(xticks=range(5),xticklabels=['N006','HALF2','HALF4','CG246','CG46'],
            ylabel='Defender win rate (%)',title=f'P{seat+1}: individual scores')
        for i,(tag,color) in enumerate(zip(('CG246','CG46'),COLORS[-2:])):
            z=data['paired_comparisons'][f'p{seat+1}'].get(tag+' - N006')
            if z is None:continue
            ci=z['ci95'];v=z['gain_pp'];err=None if ci is None else [[v-ci[0]],[ci[1]-v]]
            axes[1,seat].errorbar(i,v,yerr=err,fmt='o',color=color,capsize=4)
        axes[1,seat].axhline(0,color='#888',ls='--',lw=1)
        axes[1,seat].set(xticks=[0,1],xticklabels=['Compact 2/4/6','Compact 4/6'],
            ylabel='Change from N006 (pp)',title=f'P{seat+1}: matched changes')
    for ax in axes.flat:
        ax.grid(axis='y',which='major',alpha=.3);ax.minorticks_on();ax.grid(axis='y',which='minor',alpha=.1);ax.margins(x=.18)
    fig.suptitle('Same N006 opening and frozen D1(N006) opponent\nCompact recursive HALF0 suffixes; descriptive 95% intervals')
    FIG.parent.mkdir(exist_ok=True,parents=True);fig.savefig(FIG,dpi=150);plt.close(fig)
    before=DOC.read_text(encoding='utf8').split('\n<!-- live-results -->')[0]
    tmp=DOC.with_suffix('.md.tmp');tmp.write_text(before+'\n<!-- live-results -->\n'+text,encoding='utf8');tmp.replace(DOC)
    bundle=OUT/'live_report.tar.gz';temporary=bundle.with_suffix('.tmp')
    with tarfile.open(temporary,'w:gz') as archive:
        for path in (DOC,FIG,OUT/'results.json'):archive.add(path,arcname=path.as_posix())
    temporary.replace(bundle)
    print(json.dumps(dict(completed=data['completed'],total=data['total'])))


if __name__=='__main__':run()
