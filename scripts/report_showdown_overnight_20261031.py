"""Summarize saved dashboard observations; no training or remote operations."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT/'artifacts/showdown_overnight_20261031'
GAMES = ['4v4-hybrid','2v5-hybrid','5v3-hybrid','3v5-hybrid','5v4-hybrid','4v5-hybrid']

def main():
    views = {}
    for path in INPUT.glob('views_*.json'):
        views.update(json.loads(path.read_text(encoding='utf-8-sig'))['views'])
    data = {}
    for name in GAMES:
        v = views[name]
        rows = [r for r in v['evaluations'] if r['games_per_seat'] >= 1048576]
        data[name] = dict(evaluations=rows, summary=v['status'])
    output = ROOT/'docs/data/showdown_overnight_20261031.json'
    output.write_text(json.dumps(data, indent=2), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14,4.5), constrained_layout=True)
    groups = [('Fresh 4v4',['4v4-hybrid']),
              ('Existing five-card allocations',['2v5-hybrid','5v3-hybrid','3v5-hybrid']),
              ('New five/four-card allocations',['5v4-hybrid','4v5-hybrid'])]
    for ax,(title,names) in zip(axes,groups):
        for name in names:
            rows = data[name]['evaluations']
            x = [r['training_min']/60 for r in rows]
            y = [100*r['exploitability_estimate'] for r in rows]
            line, = ax.plot(x,y,label=name.replace('-hybrid',''),linewidth=2)
            ax.fill_between(x,[max(.001,100*r['low']) for r in rows],
                            [100*r['high'] for r in rows],color=line.get_color(),alpha=.16)
            ax.scatter(x[-1],y[-1],color=line.get_color(),s=20)
        ax.axhline(.5,color='#6b7280',linestyle='--',linewidth=1)
        ax.set_yscale('log');ax.set_title(title);ax.set_xlabel('Measured training hours (excludes O4/eval)')
        ax.set_ylabel('Direct-D1 gap (%)');ax.grid(alpha=.2,which='both');ax.legend()
    fig.suptitle('Showdown overnight review — 31 October, ~11:20 UTC\nShading: 95% sampling CI; dashed: 0.5% scheduling target',fontsize=12)
    fig.savefig(ROOT/'docs/figures/showdown_overnight_20261031.png',dpi=160)
    plt.close(fig)
    for name in GAMES:
        r=data[name]['evaluations'][-1]
        print(name,r['iteration'],round(100*r['exploitability_estimate'],4))

if __name__ == '__main__': main()
