"""Export compact matched-screen evidence; optionally plot the exported JSON."""
import argparse
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'artifacts/pbs_sog_learning_lab_20261121/matrix_recipe_screen_20261122'


def read(path,default=None):
    try:return json.loads(path.read_text())
    except FileNotFoundError:return default


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def export():
    result=dict(queue=read(STUDY/'queue.json'),status=read(STUDY/'status.json'),scores=[],targets=read(STUDY/'targets/result.json'))
    result['memory_gate']=read(STUDY/'memory_gate.json')
    result['teacher_timings']={p.parent.name:read(p) for p in STUDY.glob('teacher*/timing.json')}
    result['resume_smoke']=read(STUDY.parent/'matrix_recipe_resume_smoke/smoke_result.json')
    result['selected_run']=read(STUDY.parent/'matrix_cycles_richer_20261122/worker.json')
    base=STUDY/'base17/matches.jsonl'
    baseline=rows(base) if base.exists() else []
    base_config=read(STUDY/'base17/config.json',{})
    indexed={(r['seat'],r['index']):r for r in baseline}
    for path in sorted(STUDY.glob('*/result.json')):
        row=read(path)
        if 'scores' not in row:continue
        row=dict(name=path.parent.name,**row)
        if path.parent.name!='base17' and indexed and row.get('config',{}).get('seed')==base_config.get('seed'):
            own=rows(path.parent/'matches.jsonl');diff=[[],[]]
            for r in own:
                other=indexed.get((r['seat'],r['index']))
                if other is not None:diff[r['seat']].append(100*(r['controlled']-other['controlled']))
            if all(len(v)>1 for v in diff):
                gain=sum(statistics.mean(v) for v in diff)
                half=1.96*math.sqrt(sum(statistics.variance(v)/len(v) for v in diff))
                row['paired_gap_reduction_vs_base']=dict(value=gain,ci95=[gain-half,gain+half],
                    n=[len(v) for v in diff],note='Exploratory common-seed comparison; no correction for selection')
        result['scores'].append(row)
    (STUDY/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


def plot(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator
    data=read(path);rows=data['scores'];assert rows
    names=[r['name'] for r in rows]
    fig,axes=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[1.15,1]},layout='constrained')
    for ax in axes:
        ax.set_facecolor('#fbfcfd');ax.set_axisbelow(True)
        ax.grid(axis='x',color='#dbe3ea');ax.xaxis.set_minor_locator(AutoMinorLocator(2));ax.grid(axis='x',which='minor',color='#eef2f5')
        ax.spines[['top','right']].set_visible(False)
        ax.set_yticks(range(len(names)),names);ax.invert_yaxis()
    for seat,color,offset in [('P1','#2467ad',-.13),('P2','#b86c15',.13)]:
        means=[r['scores'][seat]['win_percent'] for r in rows]
        errors=[(r['scores'][seat]['ci95'][1]-r['scores'][seat]['ci95'][0])/2 for r in rows]
        axes[0].errorbar(means,[i+offset for i in range(len(rows))],xerr=errors,fmt='o',capsize=3,color=color,label=seat)
    axes[0].set_xlabel('Our win rate against own D1 (%)');axes[0].set_title('Individual seats');axes[0].legend(loc='best')
    axes[1].errorbar([r['gap'] for r in rows],range(len(rows)),
        xerr=[(r['gap_ci'][1]-r['gap_ci'][0])/2 for r in rows],fmt='o',color='#087e79',capsize=3)
    axes[1].axvline(0,color='#9ca9b5',linewidth=.8);axes[1].set_xlabel('100 − P1 win% − P2 win% (percentage points)')
    axes[1].set_title('Own-D1 gap · lower is better')
    fig.suptitle('Frozen continuation-game recipe screen',fontweight='bold')
    fig.text(.02,-.02,'95% sampling intervals. Exploratory screens, not exact exploitability or a confirmed ranking.',fontsize=10,color='#566778')
    out=ROOT/'docs/figures/pbs_matrix_recipe_20261122.png';fig.savefig(out,dpi=170,bbox_inches='tight');plt.close(fig)
    print(out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plot',type=Path);a=p.parse_args()
    plot(a.plot) if a.plot else export()
