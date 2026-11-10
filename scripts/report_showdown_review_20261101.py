"""Report captured dashboard data; no remote access or new evaluation."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'artifacts/showdown_review_20261101'
DOC = ROOT / 'docs/experiments/showdown_rank6/2026-11-01_04-45-00_three_gpu_review.md'


def main():
    bundles = {p: json.loads((SOURCE/f'views_{p}.json').read_text(encoding='utf-8-sig'))
               for p in (18804, 18805, 18806, 18807)}
    names = ['5v3-hybrid', '3v5-hybrid', '5v4-hybrid', '4v5-hybrid']
    views = {k: v for p in (18804, 18805, 18806) for k, v in bundles[p]['views'].items()}
    old = json.loads((ROOT/'docs/data/showdown_overnight_20261031.json').read_text())
    meta = bundles[18807]['views']['meta']
    evidence = dict(captured='2026-11-01 ~04:45 UTC', neural={n: views[n] for n in names},
                    meta=meta, previous={n: old[n]['evaluations'][-1] for n in names})
    (ROOT/'docs/data/showdown_review_20261101.json').write_text(json.dumps(evidence, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    for ax, group in zip(axes, [names[:2], names[2:]]):
        for name in group:
            rows = views[name]['evaluations']
            x = [r['iteration']/1000 for r in rows]
            line, = ax.plot(x, [100*r['exploitability_estimate'] for r in rows], lw=2, label=name[:3])
            ax.fill_between(x, [max(.001,100*r['low']) for r in rows],
                            [100*r['high'] for r in rows], color=line.get_color(), alpha=.15)
        ax.axhline(.5, color='#64748b', ls='--', lw=1)
        ax.set(yscale='log', xlabel='Training updates (thousands)', ylabel='Direct-D1 gap (%)')
        ax.grid(alpha=.2, which='both'); ax.legend()
    axes[0].set_title('5v3 / 3v5: steady, slower improvement')
    axes[1].set_title('5v4 / 4v5: large gains, still improving')
    fig.suptitle('1 November review — shaded bands: 95% sampling intervals')
    fig.savefig(ROOT/'docs/figures/showdown_review_20261101.png', dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for seat, ax in enumerate(axes):
        for strong, color, label in [(False, '#0284c7', 'Direct D1'), (True, '#ea580c', 'Optimized early + own D1')]:
            rows = sorted([r for r in meta['scores'] if r['target']==seat and r['strong']==strong], key=lambda r:r['iteration'])
            ax.errorbar([r['iteration'] for r in rows], [100*r['win_rate'] for r in rows],
                        yerr=[[100*(r['win_rate']-r['low']) for r in rows], [100*(r['high']-r['win_rate']) for r in rows]],
                        fmt='o--' if strong else 'o-', capsize=4, color=color, label=label)
        ax.set(title=f'2v5: target P{seat+1}', xlabel='Meta iteration (0 = frozen baseline)', ylabel='Target win rate (%)', xticks=[0,1,2])
        ax.grid(alpha=.2); ax.legend(fontsize=9)
    fig.savefig(ROOT/'docs/figures/showdown_meta_review_20261101.png', dpi=170); plt.close(fig)
    pct = lambda x: f'{100*x:.3f}%'
    ci = lambda r: f"{pct(r['win_rate'])} [{pct(r['low'])}, {pct(r['high'])}]" if r else 'Pending'
    lines = ['# Three-GPU review: 1 November 2026', '',
             'Read-only observations around 04:45 UTC. No new experiments or evaluations were launched for this review.', '',
             '## Operational state and dashboard repair', '',
             '- **2v5 meta, VM58333403 / port18807:** stopped at P1 candidate2 update1,500 after the 150GB disk filled during an atomic checkpoint write. The previous `checkpoint.pt` remains (4.9GiB); the failed `checkpoint.tmp` is 4.4GiB. The 1,500-update playable export has its READY marker. P2 candidates1/2 and P1 candidate1 have completed. 4v4 remains parked.',
             '- **5v3/3v5, VM55757575 / port18805:** stopped cleanly at the disk-space guard with about14GiB available. The read-only monitor had exited; restarted it and recovered current results. Its local cache had been serving stale results.',
             '- **5v4/4v5, VM58474559 / port18806:** running normally; about103GiB available. Confirmed GPU utilization at100% after a rotation handoff and O4/evaluation interval1,000 updates for both games.',
             '- Restarted only the unresponsive local18807 cache. Both18805/18807 now return fresh data without transport errors. The meta error displayed is a genuine disk-write failure, not a scoring or rendering error.',
             '- After explicit user approval, deleted only the seven completed solves’ resumable checkpoints and the failed temporary checkpoint, recovering20.8GiB. All playable policies, columns, scores and the unfinished P1 checkpoint remain. Restarted the meta-only worker. Added a pre-save check covering the complete temporary checkpoint, pending policy export and8GiB reserve; three storage/monitor tests passed. No cleanup on the other GPUs.', '',
             '## Neural hybrid progress', '',
             'Gap = 1 − (target P1 wins against own D1 + target P2 wins against own D1). Lower is better. These are restricted-attacker measurements, not exact exploitability. Each publication uses1,048,576 games per seat; intervals below cover sampling noise only.', '',
             '| Game | Previous update / gap (31 Oct ~11:20) | Latest update | Latest gap [95% CI] | P1 wins | P2 wins |',
             '|---|---:|---:|---:|---:|---:|']
    for n in names:
        r=views[n]['evaluations'][-1]; b=old[n]['evaluations'][-1]
        lines.append(f"| {n[:3]} | {b['iteration']:,} / {pct(b['exploitability_estimate'])} | {r['iteration']:,} | {pct(r['exploitability_estimate'])} [{pct(r['low'])}, {pct(r['high'])}] | {pct(r['target_p1_win'])} | {pct(r['target_p2_win'])} |")
    lines += ['', '![Neural gap histories](../../figures/showdown_review_20261101.png)', '',
              '**Interpretation:** 5v4/4v5 have reduced their gaps by roughly47% since the earlier review. Their last few publications continue to improve, so continuing the existing recipe is justified. Both seats improve; for5v4, P1 contributes the larger gain. These games remain well above the0.5% scheduling target.', '',
              '5v3/3v5 also improve: about29% and23% relative gap reductions, respectively. Recent gains are smaller than early gains. This is diminishing progress, not a demonstrated plateau:5v3 improved from1.575% at25k to1.538% at26k, while3v5 moved from1.794% at27k to1.774% at28k. Those short-window changes are small relative to individual sampling intervals. Their disks, rather than the gap stopping rule, stopped training.', '',
              '## 2v5 meta refinement', '',
              '| Target | Policy | Direct own D1: target wins [95% CI] | Optimized early + own D1: target wins [95% CI] |',
              '|---|---|---:|---:|']
    for c in meta['comparisons']:
        lines.append(f"| P{c['target']+1} | {c['label']} | {ci(c['direct'])} | {ci(c['strong'])} |")
    lines += ['', 'Baseline direct scores use1,048,576 games/seat; other scores use65,536. P1 candidate2 has no completed score yet. P2 candidate2 has no optimized-start score yet.', '',
              '![Meta results by target seat](../../figures/showdown_meta_review_20261101.png)', '',
              '**P2: no established gain.** Candidate1 improves its direct-D1 point estimate by0.204percentage points, but its optimized-start score falls from63.108% to62.247% (−0.861points). This is the important adverse result. Candidate2 returns to roughly the baseline direct-D1 score; its stronger score is pending, so we cannot conclude that adding the next responder repaired the weakness.', '',
              '**P1: suggestive but inconclusive.** Candidate1 moves direct-D1 wins from33.546% to33.672%, a small change relative to its CI. Its optimized-start score rises from33.285% to34.095%. However, its optimized attacker is actually less damaging than direct D1 (34.095% vs33.672% target wins). Therefore “optimized” does not imply a dominating attack: this is a finite1,000-update solve using noisy leaf estimates. Report both attacks; the lower target win rate is the more damaging measured attack. Do not interpret34.095% as certified strength.', '',
              'The restricted meta solve does not promise monotonic improvement against newly generated whole-game attackers. Eight-rollout leaf estimates, finite CFR optimization and the frozen suffix are plausible limitations, not diagnoses established by these scores. Existing saved update histories can inform whether solves stabilized before spending on more columns. A paired replay or longer fixed-column attacker solve would distinguish noise/underoptimization more clearly, but neither was launched here.', '',
              '## Storage and next decisions', '',
              '- Meta continuation columns total only3.5GiB compressed. The large consumers are solve checkpoints/policy snapshots (~46GiB) and older neural runs (~85GiB), not the new column files.',
              '- Approved cleanup removed the seven completed meta solves’ resumable checkpoints (16.4GiB) and the failed temporary checkpoint (4.4GiB). The unfinished P1 candidate2 checkpoint, all playable policies, values, logs and scores remain. Recovery manifest: `artifacts/showdown_2v5_meta_20261031/disk_recovery_20261101.json` on the VM. This buys headroom, not unlimited storage for later rounds; the new guard will stop safely if more room is needed.',
              '- On5v3/3v5, snapshot directories occupy roughly14GiB and49GiB respectively. Retaining a coarser historical policy grid plus latest/best policies would free substantial room while keeping all scalar evaluation history. No such thinning is authorized yet.',
              '- Keep5v4/4v5 on the current recipe. Restore storage headroom before resuming either stopped queue; avoid interpreting an idle GPU or stale dashboard as policy convergence.', '',
              '[Captured numerical evidence](../../data/showdown_review_20261101.json). [Meta experiment](2026-10-31_13-00-00_2v5_four_claim_meta.md).']
    DOC.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(DOC)


if __name__ == '__main__':
    main()
