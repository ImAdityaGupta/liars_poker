"""Reconcile final rho evidence into related documentation, preserving other work."""
import json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
data=ROOT/'docs/data';folder=ROOT/'docs/experiments/69_claim'
new=json.loads((data/'rho07_final_report_evidence_20261029.json').read_text())['metrics']
prior=json.loads((data/'showdown_rank6_precision_final_20261028.json').read_text(encoding='utf-8-sig'))
mu=next(m for m in prior['p1_precision']['metrics'] if m['tag']=='Mu11+S1')
gap=1-mu['p1_win']-new['p2_win']
half=(mu['p1_win_ci95'][1]-mu['p1_win_ci95'][0]+new['p2_win_ci95'][1]-new['p2_win_ci95'][0])/2
record=dict(p1_policy='Mu11+S1',p2_policy='rho07 extended 5000 + S2',gap=gap,
            ci95_conservative=[gap-half,gap+half],method='Sum of marginal standard errors; allows unknown covariance.')
(data/'showdown_rank6_gap_20261029.json').write_text(json.dumps(record,indent=2)+'\n')

main='2026-10-26_17-20-00_69_claim_rho_frozen_hybrid_suffix.md'
for name in (main,'2026-10-28_15-11-08_rho07_extended_cfr.md'):
    p=folder/name;s=p.read_text(encoding='utf-8')
    note=('**Final result (written up 29 October):** rho07 extended 5k scores **48.7711% '
          '[48.7436%, 48.7986%] P2 wins** against optimized early play + its own frozen D1. '
          'All requested evaluation is complete. '
          '[Full results and figures]('+main+'#final-results-completed-5k-diagnostic-29-october-write-up).\n\n')
    if '**Final result (written up 29 October):**' not in s:
        at=s.index('\n')+1;s=s[:at]+'\n'+note+s[at:]
    p.write_text(s,encoding='utf-8')

p=folder/'2026-10-28_20-56-38_69_claim_rho_tensor_precision.md';s=p.read_text(encoding='utf-8')
s=s.replace('- No saved optimized-start attacker exists for the extended 5,000-update policy.\n  Its direct-D1 result must not replace the original rho07 main diagnostic.',
'''- At the initial precision replay, the extended policy had no saved optimized
  attacker. Its separate new-column diagnostic has now completed; see below.''')
marker='## Completed extended-policy strong diagnostic (29 October)'
s=s.split(marker)[0].rstrip()+'\n\n'+marker+'''\n
The new column, early optimization and 4,194,304-game replay are complete.
Extended rho07 at 5k scores **48.7711% [48.7436%, 48.7986%] P2 wins** against
optimized early + its own frozen D1. Its direct-D1 score remains
49.3498% [49.3215%, 49.3780%]; these are different attackers.

The paired gain over original rho07 is **+0.3477 percentage points
[0.3231, 0.3722]**. [Full series results, figures, runtime and qualifications](
2026-10-26_17-20-00_69_claim_rho_frozen_hybrid_suffix.md#final-results-completed-5k-diagnostic-29-october-write-up).
[Archived evidence](../../data/rho07_final_report_evidence_20261029.json).
'''
# Keep the Markdown destination on one line for renderer compatibility.
s=s.replace('qualifications](\n','qualifications](')
p.write_text(s,encoding='utf-8')

p=ROOT/'docs/explainers/showdown_rank6_progress.md';s=p.read_text(encoding='utf-8')
row=(f'| 4 | 4 | Rho final strong evaluation complete | **Mu11+S1: 48.9551% [48.9274, 48.9828]** | '
     f'**Rho07 extended 5k+S2: 48.7711% [48.7436, 48.7986]** | **{100*gap:.3f}% [{100*(gap-half):.3f}%, {100*(gap+half):.3f}%]** |')
s=re.sub(r'^\| 4 \| 4 \|.*$',lambda _:row,s,flags=re.M)
explanation=(f'The 4v4 gap is **{100*gap:.4f} percentage points [{100*(gap-half):.4f}, {100*(gap+half):.4f}]**, '
    'for Mu11+S1 and **extended rho07+S2 at 5,000 updates**, each measured with\n'
    '4,194,304 games against its own optimized-start + frozen-D1 attacker. The gap\n'
    'CI conservatively sums marginal standard errors to allow unknown covariance.\n'
    '[Calculation](../data/showdown_rank6_gap_20261029.json). This is a restricted-\n'
    'attacker gap, not certified exploitability; P1 and P2 attacks use different\n'
    'early decision cutoffs.\n\n')
s=re.sub(r'The 4v4 gap is .*?(?=## 4v4 evidence)',lambda _:explanation,s,flags=re.S)
s=re.sub(r'\*\*Running now:\*\* the own-D1 continuation column.*?the meta loop will not resume\.',
    '**Completed:** extended rho07 at 5k now has its own optimized-start + D1 score.\nNo further training or meta iterations are running on the rho pipeline.',s,flags=re.S)
line='| Extended rho07, 5,000 | P2 | Optimized first two P1 decisions + own frozen D1 | **48.7711% [48.7436, 48.7986]** |\n'
if line not in s:s=s.replace('| Extended rho07, 5,000 | P2 | **Direct own D1 only** |',line+'| Extended rho07, 5,000 | P2 | Direct own D1 (supporting diagnostic) |')
s=s.replace('![Rho meta-iteration and fixed-menu CFR+ precision curves](../figures/showdown_rank6_rho_precision_20261028.png)',
    '![Rho final meta and stronger-attacker results](../figures/rho_final_meta_20261029.png)\n\n'
    '[Full rho results and extension figure](../experiments/69_claim/'+main+'#final-results-completed-5k-diagnostic-29-october-write-up).')
s=s.replace('Error bars are 95% sampling CIs. **The panels use different attackers** and\ntheir heights must not be directly compared. The right panel is a reconstructed\nrun: its 2,000-update policy did not exactly reproduce original rho07.',
    'Error bars are 95% sampling CIs. The curves use different attackers. The final\npoint is a reconstructed extension; its 2k policy did not exactly reproduce\noriginal rho07. The final strong score improves on original rho07 by\n**+0.3477 points [0.3231, 0.3722]** on matched evaluation streams.')
p.write_text(s,encoding='utf-8')

p=ROOT/'docs/experiments/README.md';s=p.read_text(encoding='utf-8')
entry=('**Rho final results (29 October):** [Full series, 5k extension and figures](69_claim/'+main+
    '#final-results-completed-5k-diagnostic-29-october-write-up). Extended rho07 achieves **48.7711% [48.7436%, 48.7986%] P2 wins** against optimized early + own D1; paired gain **+0.3477 points** over original rho07. More fixed-menu solving helped after late meta iterations plateaued.\n\n')
if '**Rho final results (29 October):**' not in s:
    at=s.index('\n')+1;s=s[:at]+'\n'+entry+s[at:]
p.write_text(s,encoding='utf-8')

p=ROOT/'REMOTE_EXPERIMENTS.md';s=p.read_text(encoding='utf-8')
note=('**Rho07 5k diagnostic COMPLETE (29 October documentation):** all864501 own-D1 histories, early optimization and4194304-game replay finished. '
      'P2 wins48.7711% [48.7436%,48.7986%]. Final metrics/hashes/timings/paired CIs saved locally in '
      '`docs/data/rho07_final_report_evidence_20261029.json`. No training resumed; rho meta loop remains stopped. '
      'This supersedes the RUNNING diagnostic entry below.\n\n')
if '**Rho07 5k diagnostic COMPLETE' not in s:
    at=s.index('\n')+1;s=s[:at]+'\n'+note+s[at:]
p.write_text(s,encoding='utf-8')
print(f'Updated linked reports and Showdown gap: {gap*100:.4f}% [{(gap-half)*100:.4f}, {(gap+half)*100:.4f}]')
