"""Record the completed launch and numerical batch-selection gate once."""
import json
from pathlib import Path

ROOT = Path('artifacts/pbs_own_d1_20261119')
REPORT = Path('docs/experiments/showdown_rank6/2026-11-19_04-00-00_own_d1_search_policy_campaign.md')


def main():
    check = json.loads((ROOT/'batch_selection.json').read_text())
    assert check['passed']
    receipt = json.loads((ROOT/'launch_receipt.json').read_text())
    text = REPORT.read_text(encoding='utf8')
    text = text.replace(
        'Production selects measured batch caps by depth and latest-claim region, unions\nrequested rows, and deduplicates identical PBSs while retaining independent\nrequested draws.',
        'The initial sweep supplies candidate batch caps by depth and latest-claim\nregion. Production also applies the numerical gate below: A011 uses one distinct\nPBS per solve where its learned continuation can affect play. Requested rows\nare unioned and identical inputs are reused where allowed.')
    marker = '### Full-budget numerical gate: A011 batching restriction'
    if marker not in text:
        text += '''

### Full-budget numerical gate: A011 batching restriction

The short trace checks established adapter correctness at a fixed batch shape.
A separate full-budget batch8-versus-batch1 check caught a different problem:
A011's archived CFR-AVG calculation amplifies changed floating-point arithmetic.
At two saved-PBS groups, mean root action total variation was **2.87%** (latest
35, 2048 updates) and **4.65%** (latest 50, 512 updates); maximum per-PBS mean
hand variation was 6.40% and 22.86%. Individual later/off-path action rows could
change completely. These are policy-distribution differences, not win-rate losses.

The fast batched A011 path is therefore **not used** for this evaluation.
We retain its deployed single-PBS shape for the learned two/three/four-ply
regions. Repeating the full-budget single-PBS query with different observation
schedules produced identical moments, sampled policies and belief rows. Its
sampled policy and beliefs also matched the separate archived deployment API
bit for bit. This is a scheduling restriction, not a change to A011's numerical
recipe or a claim that its underlying numerical sensitivity has been repaired.

HALF0's corresponding mean root-action TV was 0.00011% (maximum 0.00056%).
Its maximum moment difference was 0.00345; individual sampled downstream rows
still showed differences. Batched HALF0 queries remain an approximation to the
single-PBS scoring implementation, alongside the finite past-state population.
This distinction should be revisited if apparent differences in strength are small.

All original timing results remain in `benchmarks_all_measured.json`.
`benchmarks.json` contains the accepted timing cases used for scheduling;
`batch_selection.json` records the reason and the exact deployment check.
The eight private-state particles, update budgets and independent scoring
draws have not been reduced. The brief checks paused and automatically resumed
the worker, preserving its in-memory opening work.
'''
    marker = '### Overnight launch receipt'
    if marker not in text:
        text += f'''

### Overnight launch receipt

Launched **{receipt['utc']}** on the existing RTX 5090, instance 61054688.
Worker PID {receipt['worker_pid']}; dashboard PID {receipt['dashboard_pid']} at
**http://localhost:18810**. These are launch receipts; consult live status.

Queue: HALF0, GSG, A011, rotating at 4/8/16/32/64 completed trajectories
**per seat**. The target is 384 scores overall, with no hard overnight deadline.
Both opening setup passes retain the full canonical update count, so setup can
take tens of minutes before the first whole-game score. A011's 4096-update
opening is substantially more expensive than a 512-update opening. No speed
estimate for a completed own-D1 campaign is available yet.

Finished scores, compact trajectory checkpoints and query databases are on the
VM under `artifacts/pbs_own_d1_20261119`. The small report/figure/JSON bundle is
copied to the laptop every three minutes. No new training, policy modification,
deletion or VM rental is queued. Further research directions are collected in
[Search directions after GSG](2026-11-19_04-00-01_search_directions_after_gsg.md).
'''
    marker = '### Prepared terminal-budget diagnostic: not launched'
    if marker not in text:
        text += '''

### Prepared terminal-budget diagnostic: not launched

`scripts/run_pbs_terminal_budget_20261119.py` prepares a bounded comparison on
saved encountered PBSs: compressed complete solves at 128/512/2048 updates,
exact conditional best-response certificates, and canonical GSG timing. A
separate prefix check would use the same terminal reference continuation;
it would not measure deployed repeated GSG's whole-game exploitability.

The file passed a syntax check and was copied to the VM. **It has not run or
passed GPU validation.** Automatic approval review rejected launching it,
stating that it was deferred work outside the authorized overnight campaign.
The rejected command did not execute or pause the evaluator. Leave this for
scope confirmation at the morning review; no automatic terminal experiment
or policy change is queued.
'''
    REPORT.write_text(text, encoding='utf8')
    print(json.dumps(dict(report=str(REPORT), bytes=REPORT.stat().st_size)))


if __name__ == '__main__':
    main()
