"""Read-only production review. Export just root rows on VM; analyze locally."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import statistics
import time


def export_root(folder, output):
    import torch
    import zstandard as zstd
    torch.set_num_threads(1)
    for attempt in range(4):
        manifest = json.loads((folder / 'trace.json').read_text())
        raw = (folder / manifest['checkpoint']).read_bytes()
        if hashlib.sha256(raw).hexdigest() == manifest['checkpoint_sha256']:
            break
        time.sleep(.1)
    else:
        raise RuntimeError('Concurrent upper checkpoint replacement; retry review')
    with zstd.ZstdDecompressor().stream_reader(io.BytesIO(raw)) as reader:
        state = torch.load(io.BytesIO(reader.read()), map_location='cpu', weights_only=False)
    assert state['iteration'] == len(manifest['records'])
    result = dict(update=state['iteration'], source_sha256=manifest['checkpoint_sha256'])
    for name, field in [('average', 'sums'), ('current', 'p')]:
        p = state[field][0][0, :69].double().T
        assert p.shape == (246, 69) and torch.isfinite(p).all() and p.min() >= 0
        p = p / p.sum(1, keepdim=True)
        result[name] = p.tolist()
    output.write_text(json.dumps(result))
    print(json.dumps(dict(update=result['update'], bytes=output.stat().st_size)))


def report(root):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator, PercentFormatter
    base = root / 'artifacts/pbs_uniform_six_20261129'
    rows = [json.loads(line) for line in (base / 'production_review_training.jsonl').read_text().splitlines()]
    by_update = {r['update']: r for r in rows}
    rows = [by_update[i] for i in sorted(by_update)]
    last = rows[-1]
    selected = [by_update[i] for i in (100, 256, 512, 1024, 1536) if i in by_update] + [last]
    old = json.loads((root / 'docs/data/pbs_uniform_six_opening_20261129.json').read_text())
    snap = json.loads((base / 'production_review_root.json').read_text())
    w = np.array(old['weights'])
    counts = np.array([[h.count(str(r)) for r in range(1, 7)] for h in old['hands']])
    assert abs(w.sum()-1) < 1e-9
    details = {}
    policies = {name: np.array(snap[name]) for name in ('average', 'current')}
    policies.update({name: np.array(old['root_rows'][name]) for name in ('G50', '2x2_50')})
    for name, p in policies.items():
        marginal = w @ p * 100
        pair = p[:, 6:12]
        groups = {}
        for label, mask in [('no pair', counts.max(1) == 1), ('has pair or better', counts.max(1) >= 2),
                            ('has six', counts[:, 5] > 0), ('no six', counts[:, 5] == 0)]:
            groups[label] = dict(deal_percent=float(100*w[mask].sum()),
                high_percent=float(100*w[mask]@p[mask, :6].sum(1)/w[mask].sum()),
                pair_percent=float(100*w[mask]@pair[mask].sum(1)/w[mask].sum()))
        details[name] = dict(high=float(marginal[:6].sum()), high6=float(marginal[5]),
            pairs=marginal[6:12].tolist(), groups=groups,
            high6_holds6_percent=float(100*np.sum(w*p[:,5]*(counts[:,5]>0))/np.sum(w*p[:,5])),
            pair_support_percent={str(n):float(100*np.sum(w[:,None]*pair*(counts==n))/np.sum(w[:,None]*pair)) for n in range(5)},
            quads_holds4_percent=float(100*np.sum(w[:,None]*p[:,-6:]*(counts==4))/np.sum(w[:,None]*p[:,-6:])),
            hand_weighted_tv_from_average_pp=float(50*np.sum(w[:,None]*abs(p-policies['average']))))
    milestones = [dict(update=r['update'], average=r['average']['categories'], current=r['current']['categories'],
                       high6_average=r['average']['claim_percent'][5], entropy=r['average']['entropy_bits']) for r in selected]
    speeds = {f'{lo}-{hi}':statistics.median(r['seconds_per_update'] for r in rows if lo <= r['update'] <= hi)
              for lo, hi in [(10,100),(500,600),(1000,1100),(last['update']-99,last['update'])]}
    checks = {}
    for r in rows:
        if r.get('checkpoint_update') is not None:
            checks[r['checkpoint_update']] = r['checkpoint_seconds']
    result = dict(utc=last['utc'], update=last['update'], root_update=snap['update'], milestones=milestones,
                  speeds=speeds, checkpoint_seconds=checks, details=details,
                  last_window_current_high_minmax=[min(r['current']['categories']['RankHigh'] for r in rows[-100:]),
                                                   max(r['current']['categories']['RankHigh'] for r in rows[-100:])])
    (root/'docs/data/pbs_fixed_six_review_20261130.json').write_text(json.dumps(result,indent=2))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig, axes = plt.subplots(2,2,figsize=(12,8),layout='constrained')
    x = np.array([r['update'] for r in rows])
    for name, color in [('RankHigh','#2563eb'),('Pair','#ea580c')]:
        axes[0,0].plot(x,[r['average']['categories'][name] for r in rows],label=name+' average',color=color,lw=2)
        axes[0,0].plot(x,[r['current']['categories'][name] for r in rows],label=name+' current',color=color,lw=.7,alpha=.4)
    axes[0,0].set(title='Opening increasingly favors pairs',ylabel='Opening probability (%)',ylim=(0,100))
    axes[0,0].legend(fontsize=8)
    axes[0,1].plot(x,[sum(r['average']['claim_percent'][:5]) for r in rows],label='Ranks 1–5: average',color='#7c3aed')
    axes[0,1].plot(x,[r['average']['claim_percent'][5] for r in rows],label='Rank 6: average',color='#059669')
    axes[0,1].plot(x,[sum(r['current']['claim_percent'][:5]) for r in rows],color='#7c3aed',alpha=.35,lw=.7,label='Ranks 1–5: current')
    axes[0,1].plot(x,[r['current']['claim_percent'][5] for r in rows],color='#059669',alpha=.35,lw=.7,label='Rank 6: current')
    axes[0,1].set(title='Which high-card openings remain?',ylabel='Opening probability (%)',ylim=(0,25))
    axes[0,1].legend(fontsize=8)
    for name in ('TwoPair','Trips','FullHouse','Quads'):
        axes[1,0].plot(x,[r['average']['categories'][name] for r in rows],label=name)
    axes[1,0].set(title='Rare opening categories: played average',ylabel='Opening probability (%)',ylim=(0,2),xlim=(100,last['update']))
    axes[1,0].legend(fontsize=8)
    axes[1,1].plot(x,[r['seconds_per_update'] for r in rows],color='#334155',lw=.7)
    axes[1,1].set(title='Solver speed stays stable (saves excluded)',ylabel='Seconds per full update',ylim=(22,26))
    for ax in axes.flat:
        ax.set_xlabel('Completed CFR+ updates on the fixed tree')
        ax.grid(alpha=.3);ax.grid(which='minor',alpha=.12)
        ax.xaxis.set_minor_locator(AutoMinorLocator());ax.yaxis.set_minor_locator(AutoMinorLocator())
    for ax in (axes[0,0],axes[0,1],axes[1,0]):ax.yaxis.set_major_formatter(PercentFormatter(100))
    fig.suptitle('Uniform six plies + 10M selected edges: training behavior, not a strength evaluation',fontsize=13)
    for ext in ('png','svg'):
        fig.savefig(root/f'docs/figures/pbs_fixed_six_review_20261130.{ext}',dpi=160)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--export-root',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.export_root:export_root(args.export_root,args.output)
    else:report(Path(__file__).resolve().parents[1])
