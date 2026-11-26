"""Publish figures and interpretation after the finite evaluation completes."""
import json,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs_half_four import OUT,REPORT,note


def publish():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    result=json.loads((OUT/'results.json').read_text());z=result['unit_4096']
    baseline=json.loads(Path('artifacts/pbs_call_teacher_20261115/half_exact_eval/results.json').read_text())['unit_4096']
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
    allci=np.array([baseline['seat_ci95'],z['seat_ci95']]);lo=min(48,allci.min()-.8);hi=max(52,allci.max()+.8)
    for s,ax in enumerate(axes):
        for i,(data,color) in enumerate(((baseline,'#6f7e8b'),(z,'#297b9a'))):
            v=data['per_seat'][s];ci=data['seat_ci95'][s]
            ax.errorbar(v,i,xerr=[[v-ci[0]],[ci[1]-v]],fmt='o',capsize=5,color=color,ms=8)
            ax.annotate(f'{v:.3f}% [{ci[0]:.3f}, {ci[1]:.3f}]',(v,i),xytext=(0,16),textcoords='offset points',ha='center',fontsize=10)
        ax.set(yticks=[0,1],yticklabels=['Two-ply middle\ncorrected half','Four-ply blocks\ncorrected half'],xlim=(lo,hi),ylim=(-.5,1.65),xlabel='Research policy win rate (%)',title=f'Playing P{s+1} against hybrid152k')
        ax.axvline(50,color='#888888',ls=':',lw=1);ax.grid(axis='x',alpha=.25);ax.minorticks_on();ax.grid(axis='x',which='minor',alpha=.08)
    fig.suptitle('Four-ply middle blocks: same corrected half-mixture leaves and 512 updates\n95% public-trajectory intervals with action controls; not exploitability',fontsize=12)
    fig.tight_layout();fig.savefig('docs/figures/pbs_half_four_20261116.png',dpi=170);plt.close(fig)
    lines=['![Individual seat results](../../figures/pbs_half_four_20261116.png)','',
        'Independent-run differences (four-ply minus saved two-ply-middle reference):']
    for s in (0,1):
        diff=z['per_seat'][s]-baseline['per_seat'][s]
        radii=[(a['seat_ci95'][s][1]-a['seat_ci95'][s][0])/2 for a in (z,baseline)]
        radius=sum(r*r for r in radii)**.5
        lines.append(f"- P{s+1}: {diff:+.3f}pp, approximate 95% interval [{diff-radius:+.3f},{diff+radius:+.3f}].")
    lines+=['','These intervals describe sampling uncertainty for this fixed matchup. Changing block depth also changes how long the selected strategy is retained. A score change does not establish a full-game exploitability change. The saved benchmark values and evaluation PBSs have not been used for learning.']
    note('\n'.join(lines));(OUT/'published.json').write_text(json.dumps(dict(complete=True,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))))


def main():
    # Preserve the short setup failure in the human-readable history as well.
    text=REPORT.read_text(encoding='utf8')
    if 'result-path serialization' not in text:
        note('The first sweep stopped after its successful GPU parity gate because the result path was passed as a string rather than a Path. This result-path serialization error was fixed and the sweep restarted; no evaluation trajectories had run. Original failure remains in runner.log.')
    while True:
        if (OUT/'results.json').exists():break
        if (OUT/'status.json').exists() and json.loads((OUT/'status.json').read_text()).get('kind')=='failed':return
        time.sleep(20)
    publish()


if __name__=='__main__':
    if '--detach' in sys.argv:
        with (OUT/'publisher.log').open('a') as f:
            p=subprocess.Popen([sys.executable,'-u',__file__],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=p.pid)))
    else:main()
