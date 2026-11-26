"""Add a readable study overview without replacing live result sections."""
import json
from pathlib import Path

REPORT=Path('docs/experiments/showdown_rank6/2026-11-20_04-20-00_gsg_handoff_repair.md')
OVERVIEW='''
## Read this first: what is running and why

**This is an evaluation study, not a new learning run.** The question is whether
GSG's attacked play improves when we rebuild the *whole policy*, including its
opening, using frozen A011 learned continuation values, modified CFR-AVG and
more solver updates. Merely replacing a local decision after the old opening
did not fix the selected bad handoffs.

### Two distinct experiments

| Experiment | Status and purpose | What its numbers mean |
|---|---|---|
| Six saved handoff positions, 11 variants each | Complete: 66 local comparisons. Diagnose the original failure. | Probability the local policy chooses CALL, and CALL value under assumed versus actual attacker beliefs. **Not game win rates.** |
| One rebuilt candidate, evaluated in both seats | Whole-game scoring in progress, with resumable records. Test whether changing the complete policy helps. | Candidate win percentages with approximate 95% sampling intervals. **Not full D1 exploitability.** |

At the six selected handoffs, CALL would win 96.98% on average against the
actual attacker range, but the carried beliefs valued it at 30.21%. More local
updates, different leaves or full hand representation barely changed the
decision. This points to inherited beliefs as a major issue *on these selected
positions*, rather than demonstrating a global bug or a universal cure.

### The candidate being tested

- Frozen A011 value network: no fitting and no new labels.
- Four-ply base blocks, with three 32-update growth passes selecting additional
  branches up to depth eight; extra edge budget equals the base tree's budget.
- Modified CFR-AVG; 4,096 opening updates, 2,048 middle updates and 512 from
  latest-claim index 48. Refresh learned residuals every four updates.
- Original 0.0001 hand-mass compression; full support at the opening. Solve to
  terminal outcomes with at most 12 remaining claims.
- Private linear sampling of CFR iterates; commit to the selected block before
  resolving. No access to the opponent's actual private hand or hidden seed.
- Candidate ID: `learned_gsg_o4096_m2048_v2`.

### What would count as progress?

| Opponent | Why include it? | What success would and would not show |
|---|---|---|
| Old GSG short attacker | Re-test the vulnerability that motivated this study. | Better results show that this fixed attack transfers less well. Its model still assumes the old GSG opening. |
| Fresh candidate short attacker | Rebuild the attack's opening model from the new candidate. | This is the more relevant robustness check; its cheap suffix still makes it a restricted attack, not a full own-D1 responder. |
| Hybrid152k | Check ordinary fixed-opponent strength in both seats. | A useful reference match, but winning it cannot certify low exploitability. |
| A011 versus a refined eight-state attacker | Strengthen our reference measurement using 56 additional P1 trajectories. | Helps decide whether the new candidate is competitive with A011; the attack remains approximate. |

The candidate changes several ingredients together. Even a good result would
not isolate which ingredient caused it. Conversely, if only the old attack
looks weaker while the fresh attack still wins heavily, the central robustness
problem remains.

### Queue, counts and dashboard

1. Score **16 games per opponent per seat**: 96 candidate trajectories in total.
   The shared opening has sampled 64 prefixes per seat for the first two
   opponents. The fresh attacker requires another shared pass using its new
   opening model; that is not a restart of learning.
2. Prepare the additional A011 controls and eight construction states; score
   its 56 additional P1 games.
3. Extend the candidate to **32 per opponent per seat**, reusing existing games.
4. Extend to **64** only if neither short attack's P1 upper interval is below
   40%. This is a compute-allocation rule, not a significance test.
5. Finish visibly. Do not resume the old paused own-D1 worker or learning.

[Dashboard on localhost:18810](http://localhost:18810) shows whole-game counts,
explicit opponent names, P1/P2 win percentages and confidence intervals, the
current local solve, and the queue. The completed six-position diagnostic is
separate. All graph axes are labeled; drag/scroll zoom and reset are enabled.

**Reading uncertainty:** intervals measure trajectory sampling noise, not
attacker approximation or policy-selection uncertainty. Rollout controls can
greatly reduce variance against hybrid while helping much less against a bad
attack. One game's adjusted score can lie outside [0, 1]; do not clip it.

### 20 November: latest failure and runtime repair

At 14:09 UTC, `H152_p2_0013` failed with CUDA OOM while ranking branches for a
local solve. The dashboard incorrectly showed only the coordinator's generic
exit-code error. **55 whole-game records, the opening and all prefixes survived.**
The headline "66 comparisons" referred to the completed local diagnostic and
was not current scoring progress.

The failed solve kept almost 9 GiB of CUDA graph workspace alive while running
an independent eager branch-ranking pass. Replaying the full path also exposed
the same unnecessary overlap at final sampled-policy export. The runtime fix
releases graphs before those eager phases and temporarily moves unused
second-half averages/previous leaf values to host memory during branch ranking.
It restores that state exactly. Policies, beliefs, budgets, sampling and
selection formulas are unchanged.

Validation: 27 CPU/CUDA tests passed, including bit-exact branch scores, solver
state restoration and sampled-policy/belief parity. The exact failed position
now completes selection and export: 1,184,489 edges, 220/235 retained hands,
85.52 seconds for the five-update runtime probe (mostly growth/setup), peak
allocated 16.10 GiB and reserved 24.11 GiB. This was a memory test, not a new
policy score. It is the largest by base-edge/hand work among the 107 unfinished
saved opening prefixes inspected. Allocator retries still occurred near the
memory limit; the probe does not guarantee every future position will fit.

Source receipts, original files, the failure traceback, tests and replay logs
are preserved under `artifacts/pbs_repair_20261120/frontier_fix`. The earlier
native SIGSEGV remains a separate, unconfirmed fault; its one-retry policy is
unchanged. No saved experiment artifacts were deleted.

'''

release=Path('artifacts/pbs_repair_20261120/memory_plan/release.json')
if release.exists():
    evidence=json.loads(release.read_text());probe=evidence['replay']['records'][0]
    OVERVIEW+='''
#### Follow-up: full-campaign memory headroom

The 14:48 restart exposed one more peak at 14:50, while preparing CUDA graphs.
The isolated root test had less retained opponent data than the full campaign.
The final fix therefore adds a conservative memory plan: large local solves
still compute on the GPU, but keep exact residual caches in pinned host memory
and avoid captured graph workspaces. Smaller solves retain graphs. It also
initializes zero-regret uniform policies directly, avoiding large, unnecessary
normalization arrays. No action, hand, precision or update budget is removed.

'''+f'''The final largest-root replay took **{probe['seconds']:.2f}s** with
**{probe['peak_reserved_gib']:.2f} GiB peak reserved memory**, versus 24.11 GiB
for the earlier narrow repair. This provides about 6 GiB more headroom on the
same GPU. **{evidence['tests']} tests passed**, including bit-exact float32 and
float64 policy/belief comparisons between graph mode and host-cache GPU mode.
Release recorded at **{evidence['utc']}**; records and source receipts retained
under `artifacts/pbs_repair_20261120/memory_plan`. The queue resumes the same
unfinished game and keeps all 55 previously completed records.

'''

release=Path('artifacts/pbs_repair_20261120/lifetime_fix/release.json')
if release.exists():
    evidence=json.loads(release.read_text());check=evidence['validation']
    OVERVIEW+='''
#### 15:27 failure: full-tree temporary lifetimes, not another isolated root

The difficult local game completed after the earlier fixes, and all **64**
first-stage whole-game records were saved. The next failure occurred when
starting the **fresh-attacker opening replay**: leaf feature construction
requested 168 MiB while the process already allocated 23.97 GiB. The stopped
legacy evaluator still owns about 6.12 GiB; it was not resumed or terminated.

The recurring issue was overlapping full-tree arrays and incomplete lifecycle
testing. Individual-root tests had not exercised the opening, its callbacks and
subsequent export together. The repaired implementation now:

- Releases current-strategy reaches before averaged-leaf inference and
  recomputes them for backup with the same operations.
- Gathers frontier hand factors in the existing 16,384-row neural chunks,
  instead of first copying the entire frontier for both seats.
- Bounds backward-pass gathers/products by complete decision nodes, preserving
  each parent's action-reduction order.
- Bounds reach propagation as well: independent raise-edge products no longer
  materialize full-level gathers.
- Installs leaf values before constructing current reaches and frees the
  redundant frontier copy; averaging and normalization use bounded products.
- Releases regret-update temporaries at their last use, and releases query
  engines after every opening callback. Cached attacker answers remain intact.
- Logs allocated, reserved, peak and available GPU memory during production.
- Uses the VM's RAM filesystem for temporary checkpoint decompression when
  sufficient RAM is available. The roughly 7 GiB scratch image no longer needs
  to fit alongside compressed checkpoints on the nearly full experiment disk.

No change to the frozen network, leaf precision/batch size, hand support,
growth budget, CFR updates, private draws or whole-block commitment was needed.

'''+f'''Validation: **{evidence['tests']} CPU/CUDA tests passed**. Direct comparisons
with the archived pre-fix engine were bit-exact for sampled policies, beliefs,
regrets and averaged solver state, in float32/float64 and both actors. The full
**{check['edges']:,}-edge / 246-by-246-hand opening** was tested with both old
and fresh attacker models loaded, real callback queries, prefix save/load,
checkpoint restoration, frontier evaluation and full moment export. Peak
allocated GPU memory was **{check['after_export']['peak_allocated_gib']:.2f} GiB**;
the fresh/cached solve plus callbacks took **{check['seconds']:.1f}s** for
{check['updates']} diagnostic updates. This is a runtime regression, not a new
playing-strength result. The previous narrow fixes did not meet this test.

Release: **{evidence['utc']}**. Sources, original receipt, validation logs,
stage memory profile and hashes of all 64 saved scores are retained under
`artifacts/pbs_repair_20261120/lifetime_fix`. The same evaluation queue resumes
from saved progress. The earlier native SIGSEGV is still not explained by a
captured traceback; it is not claimed to have been diagnosed conclusively.

'''

text=REPORT.read_text(encoding='utf8')
begin='<!-- readable-overview -->';end='<!-- /readable-overview -->'
if begin in text:
    head,tail=text.split(begin,1);_,tail=tail.split(end,1)
else:
    title,tail=text.split('\n',1);head=title+'\n\n'
REPORT.write_text(head+begin+'\n'+OVERVIEW+end+'\n'+tail.lstrip('\n'),encoding='utf8')
print(REPORT)
