"""Document the saved million-game evaluations; no experiments are run."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
data=json.loads((ROOT/'artifacts/showdown_review_20261101/meta_million.json').read_text(encoding='utf-8-sig'))['views']['meta']
(ROOT/'docs/data/showdown_meta_million_20261101.json').write_text(json.dumps(data,indent=2))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
for seat,ax in enumerate(axes):
    for strong,color,label in [(False,'#0284c7','Direct own D1'),(True,'#ea580c','Optimized early + own D1')]:
        rows=sorted([r for r in data['scores'] if r['target']==seat and r['strong']==strong],key=lambda r:r['iteration'])
        ax.errorbar([r['iteration'] for r in rows],[100*r['win_rate'] for r in rows],
                    yerr=[[100*(r['win_rate']-r['low']) for r in rows],[100*(r['high']-r['win_rate']) for r in rows]],
                    fmt='o--' if strong else 'o-',color=color,capsize=4,label=label)
    ax.set(title=f'2v5: target P{seat+1}',xlabel='Meta iteration (0 = baseline)',ylabel='Target win rate (%)',xticks=[0,1,2])
    ax.grid(alpha=.2);ax.legend(fontsize=9)
fig.suptitle('1,048,576 games per point; 95% sampling intervals')
fig.savefig(ROOT/'docs/figures/showdown_meta_million_20261101.png',dpi=170)
def score(r):
    return 'Pending' if r is None else f"{r['win_rate']*100:.4f}% [{r['low']*100:.4f}%, {r['high']*100:.4f}%]"
lines=['# 2v5: million-game evaluation and CFR optimization','',
       '1 November 2026. Extends existing scores, preserves continuation estimates, sampling streams, target policies and frozen attackers. Baseline direct-D1 scores already had1,048,576 games and were retained. No new continuation columns were needed for rescoring.','',
       '## Higher-precision results','',
       '| Target | Policy | Own D1 win rate [95% CI] | Optimized early + own D1 win rate [95% CI] |',
       '|---|---|---:|---:|']
for c in data['comparisons']:lines.append(f"| P{c['target']+1} | {c['label']} | {score(c['direct'])} | {score(c['strong'])} |")
lines+=['','![Million-game results](../../figures/showdown_meta_million_20261101.png)','',
        'The small direct-D1 gains at65,536 games mostly disappear. P1 candidate1 gains0.0333percentage points; P2 candidate1 gains0.0149points. P2 candidate2 is0.1167points below baseline against direct D1. Under optimized early play, P2 candidate1 is0.9210points below baseline. P1 candidate1 still scores better against its optimized attacker than against direct D1, confirming this is not just the previous wide sampling interval. A finite noisy-leaf solve need not produce a dominating attacker.','',
        'Seven existing score sets were extended to one million games. Full per-set runtime, including policy initialization, was about16–40seconds; this is small relative to training and continuation construction. CIs cover evaluation sampling, not leaf estimation or attacker optimization error.','',
        '## Real-table profile and optimization','',
        '- Four menu columns, actual retained P1 checkpoint,32,768 deals per traverser/update, same microbatch and parent chunk settings as production.',
        '- Baseline update: approximately2.64–2.68s. CPU gathers consumed about2.04s, index transfers0.044s and value uploads0.054s. Approximately21.3million leaf queries/update.',
        '- GPU-resident synthetic leaves had understated this cost. This measurement uses the actual saved continuation arrays.',
        '- Separate-column gather medians:0 workers2.678s;2 workers2.006s;4 workers1.426s;8 workers1.084s;16 workers0.923s;32 workers0.954s.16 workers is the best measured setting in this sweep.',
        '- Values remain FP16 in storage and FP32 when gathered. Independent output slices preserve ordering and do not change the samples, menu, regret clipping or averaging rule. Bitwise leaf-lookup tests passed.',
        '- CUDA atomic reductions can vary in summation order; one alternate-layout comparison exceeded the initial2e-5 relative tolerance at one entry. A deterministic full-state comparison is required before production deployment; see completion notes below.',
        '- Single-column diagnostic solves are being checked for GPU-resident values. Multi-column candidate solves use parallel host gathers.',
        '', '## Compressed resumable state','',
        'New rolling checkpoints stream directly through lossless Zstandard compression. Saving hashes the uncompressed stream and then decompresses/verifies every byte before atomically replacing the previous checkpoint. Restore uses a temporary disk file for Torch ZIP seeking, so the entire decompressed archive is not also held as Python bytes. The Zstandard frame checksum validates restoration; the sidecar hash is audit metadata, avoiding a two-file atomicity dependency.',
        '', 'The same solve’s legacy uncompressed checkpoint is removed only after verified compressed replacement. No playable policy snapshots or continuation tables are pruned by this change. Conservative disk checks still reserve room for an uncompressed-size temporary allocation and8GiB headroom.',
        '', '[Numerical evidence](../../data/showdown_meta_million_20261101.json). [Original experiment](2026-10-31_13-00-00_2v5_four_claim_meta.md).']
(ROOT/'docs/experiments/showdown_rank6/2026-11-01_05-00-00_2v5_cfr_optimization_and_precision.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
