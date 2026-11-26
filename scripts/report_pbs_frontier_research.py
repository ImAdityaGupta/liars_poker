"""Publish compact findings from the live depth/selection research campaign."""
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPORT=Path('docs/experiments/showdown_rank6/2026-11-18_04-15-00_handoff_depth_and_branch_selection.md')


def read(folder,name='results.json'):
    p=Path('artifacts')/folder/name
    return json.loads(p.read_text()) if p.exists() else None


def append(marker,text):
    if marker not in REPORT.read_text(encoding='utf8'):
        with REPORT.open('a',encoding='utf8') as f:f.write('\n## '+marker+'\n\n'+text+'\n')


fast=read('pbs_half_fast_20261118')
numeric=read('pbs_half_packing_audit_20261118')
if fast and numeric:
    lines=['The finite performance sweep compared 28 production-shaped solves. Skipping the unused seat\'s leaf-value contractions reproduced the reference policy exactly in all four tested solve configurations. Representative 128-update times:',
        '', '| Latest claim | Depth | Original (s) | Seat-only (s) | Speedup |', '|---|---|---|---|---|']
    for root in sorted({r['root'] for r in fast}):
        for depth in (2,4):
            rows={r['method']:r for r in fast if r['root']==root and r['depth']==depth}
            o,s=rows['original']['solve_seconds'],rows['seat_only']['solve_seconds']
            lines.append(f"| {rows['original']['last']+1} | {depth} | {o:.3f} | {s:.3f} | {o/s:.2f}x |")
    lines+=['','Packing heterogeneous last claims into larger GEMMs was up to about six times faster on a small two-ply tree, but only modestly faster at four plies. This is not a sixfold whole-policy speedup. Very small packed chunks made four-ply solving slower.',
        '', 'The packed and grouped formulas agree in float64 at the three examined actual PBSs. Float32 changes a few almost-tied best-action choices (selected-action loss below 0.000001 utility in the single-leaf audit). Weighted leaf-value differences were around 1e-7; repeated CFR can amplify these into policy differences. No payoff/sign bug was found in this audit. Packed arithmetic is not silently substituted into the matched handoff experiment.',
        '', 'The 20-remaining-claim terminal diagnostic exhausted memory only during final average-policy materialization after 2,048 updates. The three smaller completed cases were retained. The diagnostic now releases solver graphs before normalization, normalizes one layer at a time, and evaluates each best response separately; small-game results match the original path exactly. A retry is queued. Production evaluator files remain unchanged.']
    append('Numerical audit and useful speed improvement', '\n'.join(lines))

tails=read('pbs_tail_oracle_20261118') or []
if len(tails)>=4 and read('pbs_tail_oracle_20261118','status.json').get('kind')=='complete':
    lines=['At each actual PBS, solve the complete remaining game with terminal payoffs and 2,048 CFR+ updates. The reported reference gap is computed by exact best responses. Then replace **only the first two plies** with the candidate search policy, retaining the same complete-tail continuation for all candidates. This isolates planning quality; it is neither a whole-game exploitability estimate nor an evaluation of deploying repeated candidate resolves.',
        '', '| Latest claim | Remaining raises | Reference gap (pp) | HALF2 extra gap | HALF4 extra gap | HALF6 extra gap | Reach 10% | Refutation 10% |', '|---|---|---|---|---|---|---|---|']
    fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained')
    names=['half2','half4','half6','reach10','refute10'];colors=['#667085','#208c8a','#3d65aa','#ba7a2e','#9d55a0']
    for r in tails:
        z={x['method']:x for x in r['comparisons']}
        lines.append(f"| {r['last']+1} | {r['remaining']} | {r['oracle']['gap_percent']:.5f} | "+' | '.join(f"{z[n]['extra_gap_pp']:.5f}" for n in names)+' |')
    for i,n in enumerate(names):
        vals=[next(z['extra_gap_pp'] for z in r['comparisons'] if z['method']==n) for r in tails]
        ax.bar(np.arange(len(tails))+(i-2)*.15,np.maximum(vals,1e-6),width=.14,label=n,color=colors[i])
    ax.set(xticks=np.arange(len(tails)),xticklabels=[f"claim {r['last']+1}\n{r['remaining']} raises remain" for r in tails],
        yscale='log',ylabel='Extra conditional BR gap vs reference (percentage points)',title='Do deeper searches improve early decisions in complete tails?')
    ax.grid(axis='y',which='both',alpha=.2);ax.set_axisbelow(True);ax.legend(ncol=5,fontsize=9)
    fig.savefig('docs/figures/pbs_terminal_depth_20261118.png',dpi=170);plt.close(fig)
    lines+=['','![Complete-tail checks](../../figures/pbs_terminal_depth_20261118.png)',
        '', 'Candidates use 512 updates. “10%” here means added-edge budget, not number of frontier nodes. A reference solve is approximate equilibrium with a measured residual gap; exact refers to the subsequent best-response calculation. The positions are deliberately selected diagnostic examples, not a reach-weighted estimate of overall benefit.']
    append('Complete-tail checks on four encountered PBSs','\n'.join(lines))

cost=read('pbs_frontier_cost_20261118') or []
if cost and read('pbs_frontier_cost_20261118','status.json').get('kind')=='complete':
    lines=['This screen holds **extra public edges** approximately equal across selectors. Every legal action remains represented, and expansion adds two plies to a public frontier for all hands. Selection is based only on the local PBS. It does not know the scoring deal or the deeper answer.',
        '', 'Reach prioritizes jointly likely branches; CF includes unilateral deviations; refutation measures the gain from replacing HALF0\'s assumed CALL with a better response; refute-CF removes the acting player\'s earlier action probabilities from that probe. Random selection is a compute-matched reference.',
        '', '| Claim | Method | Seconds | Edges | Root TV from full4 |', '|---|---|---|---|---|']
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    methods=['shallow','reach','cf','random','refute','refute_cf'];colors=['#667085','#208c8a','#3d65aa','#ba7a2e','#9d55a0','#e06f51']
    for r in cost:
        for z in r['comparisons']:
            lines.append(f"| {r['last']+1} | {z['name']} | {z['seconds']:.2f} | {z['edges']:,} | {100*z['root_tv_to_full']:.3f}% |")
    for m,color in zip(methods,colors):
        rows=[(r,next(z for z in r['comparisons'] if z['name']==m)) for r in cost]
        axes[0].plot(range(len(rows)),[100*z['root_tv_to_full'] for r,z in rows],'-o',label=m,color=color)
        ratios=[z['seconds']/next(s['seconds'] for s in r['comparisons'] if s['name']=='full') for r,z in rows]
        axes[1].plot(range(len(rows)),ratios,'-o',label=m,color=color)
    axes[0].set(xlabel='Distinct encountered PBS',ylabel='Root total variation from full4 (%)',title='Agreement, not a strength guarantee')
    axes[1].set(xlabel='Distinct encountered PBS',ylabel='Solve seconds / full4 seconds',title='Selected solve cost (probe excluded)')
    for ax in axes:
        ax.set_xticks(range(len(cost)),[f"{chr(65+i)}\nclaim {r['last']+1}" for i,r in enumerate(cost)])
        ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2)
    fig.savefig('docs/figures/pbs_frontier_cost_20261118.png',dpi=170);plt.close(fig)
    lines+=['','![Equal-budget selection results](../../figures/pbs_frontier_cost_20261118.png)',
        '', 'The shallow solve and selection probe are additional setup work. Per-method times above measure the resulting solve, so policy-level timing must add this overhead. A good match to full4 can still match a wrong leaf approximation; terminal certificates and whole-game checks are needed as separate evidence.']
    append('Equal-cost branch-selection follow-up','\n'.join(lines))
beliefs=read('pbs_handoff_beliefs_20261118','summary.json')
bc=read('pbs_belief_tail_20261118')
if beliefs and bc:
    lines=['A separate saved-data audit reconstructs the fourth public action from the original prefix RNG and the cached frozen attacker. The reconstructed public history and internal PBS match the recorded handoff (CPU/GPU normalization checked within 2e-8). The scoring joint distribution is used **only offline**, never passed to branch selection, the playable resolver, or attacker construction.',
        '', 'On the 12 P1 and 4 P2 streams that reached a non-forced first handoff, the mean conditional opponent-hand TV between internal model beliefs and the actual scored distribution was about 90.6% and 88.5%, respectively. These are distributions conditioned on the sampled stream; a mixture over hidden draws is a different object. This is not automatically a programming error: opponent actions follow D1, while the internal beliefs follow the modeled average policy.',
        '', 'For three complete tails, compare the same model-PBS equilibrium policy under (a) its original beliefs and (b) the scoring distribution. The latter factors into valid compatible-deal likelihoods to L1 error below 3e-16. Also solve a hindsight game with those scoring likelihoods. That hindsight policy is **not deployable without knowing the opponent/hidden-state information used by this diagnostic**.',
        '', '| Latest claim | Target seat | Model-PBS gap (pp) | Same policy, scoring-distribution gap (pp) | Target guarantee, same policy | Target guarantee, hindsight oracle |', '|---|---|---|---|---|---|']
    for r in bc:
        key=f"p{r['seat']+1}_win"
        lines.append(f"| {r['last']+1} | P{r['seat']+1} | {r['model_belief_score']['gap_percent']:.6f} | {r['same_policy_actual_belief_score']['gap_percent']:.5f} | {r['same_policy_actual_belief_score'][key]:.3f}% | {r['hindsight_score'][key]:.3f}% |")
    lines+=['', 'Interpretation: deeper search can solve the assumed conditional game much better without repairing upstream strategy/belief inconsistency. Two examples have a large mismatch; one does not. These conditional examples do not estimate whole-game exploitability, do not prove the belief update code is wrong, and do not establish a profitable deployable range adjustment. They motivate retaining a full-game attacker check and eventually examining safety/reference values, rather than equating local convergence with global strength.']
    append('Belief mismatch can dominate local search error','\n'.join(lines))
support=read('pbs_hand_support_20261118')
if support:
    chosen=[r for r in support if r['budget']==1e-4]
    lines=['Another structural opportunity is private-hand concentration. Restrict each player to a set of hands whose omitted marginal mass is at most half a chosen budget; measure the joint compatible-deal mass discarded exactly. This removes private hands, not public actions.',
        '', 'If discarded joint mass is delta, then any legal extension of the kept-game policies satisfies this conditional-game bound:',
        '', '`full gap <= delta + (1 - delta) * kept-game gap`',
        '', 'Here gaps are fractions; multiply by 100 for percentage points. Each seat\'s worst-case win rate is at least `(1-delta)` times its kept-game guarantee. This follows by splitting any fixed-policy/deviation payoff over kept and discarded chance deals. A small-game test explicitly lifts the policy and checks exact best responses. It is not a whole-game safety bound when the root beliefs are wrong.',
        '', '| Public ply | Latest claim | Kept P1/P2 hands | Joint mass discarded | Padded matrix-work fraction |', '|---|---|---|---|---|']
    for r in chosen:
        if r['public_ply']>=6 or r['last'] in (48,55):
            lines.append(f"| {r['public_ply']} | {r['last']+1} | {r['retained'][0]} / {r['retained'][1]} | {100*r['dropped_mass']:.5f}% | {100*r['payoff_work_ratio']:.2f}% |")
    lines+=['', 'The ply-eight example retains 33/16 hands instead of 246/246 while discarding less than 0.01% of its modeled chance mass. That could make complete solving materially cheaper. Timings/certificates are queued; this envelope is not yet a measured speedup or a deployed pruning rule.']
    append('A bounded hand-support compression opportunity','\n'.join(lines))
growth=read('pbs_growing_20261118')
if growth and read('pbs_growing_20261118','status.json').get('kind')=='complete':
    lines=['The reference is now full four-ply search with **2,048 updates**, rather than treating the original 512-update policy as converged. Selected trees still contain every legal action, with a 10% added-edge budget. Each growth pass solves the current tree, recomputes frontier reach, and adds another share of the budget; the final policy is then solved from scratch on the selected tree.',
        '', '| PBS / claim | Growth schedule + final updates | Total seconds | Root TV from full4/2048 |', '|---|---|---|---|']
    for r in growth:
        for z in r['comparisons']:
            lines.append(f"| {chr(65+r['root'])} / {r['last']+1} | {z['method']} | {z['seconds']:.2f} | {100*z['root_tv_to_2048']:.3f}% |")
    lines+=['', 'On PBS A, four 64-update growth passes plus 512 final updates took 37.3 seconds and reduced TV to 5.76%, compared with 8.39% for one 128-update selection pass. Increasing the final solve to 2,048 updates after two growth passes took 95.1 seconds and reached 6.05%. On PBS C, extra final updates were much more effective. This supports adaptive allocation, but does not identify a universally best schedule.',
        '', 'All times include selection. Root-policy agreement is a diagnostic, not a win-rate or exploitability result. These three positions were chosen from the initial handoff pilot; a subsequent whole-game comparison needs fresh streams.']
    append('Growing the tree versus only increasing iterations','\n'.join(lines))
actions=read('pbs_depth_decisions_20261118')
if actions:
    r=actions[0];lines=['The hardest early example has public actions: '+ ' -> '.join(r['public_actions'])+'. The changes are concentrated in particular hands, rather than being a uniform shift toward raising.',
        '', '| Own ranks | Action | HALF2 | HALF4 |', '|---|---|---|---|']
    for h in r['examples'][:2]:
        hand=', '.join(str(i+1) for i,n in enumerate(h['hand_counts']) for _ in range(n))
        for a in h['actions']:
            lines.append(f"| {hand} | {a['action']} | {100*a['half2']:.2f}% | {100*a['half4']:.2f}% |")
    lines+=['', 'These are reach-weighted average CFR policies from the local diagnostic. Actual play still samples a private linear-weighted iterate and follows its whole block. The differences show what deeper planning changes; they do not by themselves prove that the changed actions are better.']
    append('Concrete changes at an encountered decision','\n'.join(lines))
probe=read('pbs_probe_selection_20261118');bundle=read('pbs_bundle_selection_20261118')
if probe and bundle and read('pbs_bundle_selection_20261118','status.json').get('kind')=='complete':
    lines=['Two additional allocation ideas were tested. The value-error probe runs 32-update two-ply solves at the shallow frontier in batches, then prioritizes discrepancies from HALF0. The bundle selector expands all opponent replies after selected root actions, which avoids allocating depth to only some replies of an action. Both retain all actions in the final game.',
        '', '| PBS / claim | Selector | Probe seconds | Final solve seconds | Root TV from full4/512 |', '|---|---|---|---|---|']
    for rows in (probe,bundle):
        for r in rows:
            for z in r['comparisons']:
                lines.append(f"| {chr(65+r['root'])} / {r['last']+1} | {z['method']} | {z['probe_seconds']:.2f} | {z['seconds']:.2f} | {100*z['root_tv_to_full']:.3f}% |")
    lines+=['', 'Probe time is paid once per PBS and shared across its probe-based selectors in this experiment. It must be added to solve time when judging a playable policy. The bundle selector uses an initial shallow solve, whose cost is also additional. Reference here is full4/512, distinct from the stronger reference in the growth study.']
    append('Value-error probes and complete-action bundles','\n'.join(lines))
compact=read('pbs_compact_terminal_20261118')
if compact and read('pbs_compact_terminal_20261118','status.json').get('kind')=='complete':
    lines=['Measured complete-game solves after private-hand compression, with 2,048 CFR+ updates and exact conditional best-response certificates. No public action is removed. The final bound adds the exact omitted compatible-deal mass to the kept-game residual gap.',
        '', '| Claim | Raises left | Kept P1/P2 | Removed chance mass | Seconds | Peak GPU GiB | Full conditional gap bound (pp) |', '|---|---|---|---|---|---|---|']
    for r in compact:
        lines.append(f"| {r['last']+1} | {r['remaining']} | {r['hands'][0]} / {r['hands'][1]} | {100*r['discarded_mass']:.6f}% | {r['seconds']:.2f} | {r['peak_gib']:.2f} | {r['full_conditional_gap_bound_pp']:.6f} |")
    lines+=['', 'Peak memory is this process\'s PyTorch allocation; the paused precision worker separately occupies about 4.2 GiB. The claim-49 uncompressed complete-tail solve took 441.7 seconds in the earlier diagnostic. Bounds apply to the stated model PBS and any legal extension on discarded hands; they do not fix the belief mismatch described above or establish whole-game safety.']
    append('Measured compressed complete-tail solves','\n'.join(lines))
coverage=read('pbs_expansion_coverage_20261118')
if coverage:
    lines=['![Selected public branches](../../figures/pbs_expansion_coverage_20261118.png)',
        '', 'A 10% added-edge budget covers **93.46%, 99.64%, and 99.99%** of the shallow policy\'s depth-two frontier reach at PBSs A, B, and C. These percentages are conditional on reaching that frontier; the frontier itself receives 30.86%, 3.68%, and 33.96% of root probability, respectively.',
        '', 'That is encouraging for selective work, but it is not enough to justify a probability cutoff. On PBS A, the same selection covers only 31.46% of the unilateral-deviation importance score. A currently unlikely action can become attractive after its continuation is improved. The CF selector covers more of that score but performed less well in the initial solve comparison. This is why staged re-solving is more promising than a permanently fixed list of "important" histories.',
        '', 'The heatmaps use public two-action sequences, not private hands. Category boundaries are shown; numerical closeness of raises is not used as a selection feature. No actions are removed.']
    append('Why ordinary reach is useful but insufficient','\n'.join(lines))
if growth and probe and bundle and compact and read('pbs_bundle_selection_20261118','status.json').get('kind')=='complete':
    append('Decision after the finite diagnostic campaign', '\n'.join([
        '| Idea | Decision and evidence |', '|---|---|',
        '| Staged public-tree growth | Advance to whole-game handoff testing. Four cheap growth passes helped the hardest early example; results vary across PBSs. |',
        '| Probe every frontier with extra local solves | Park for now. The probe cost 27-43 seconds per tested root and generally did not beat cheaper reach selection enough to justify it. |',
        '| Expand complete sets of opponent replies | Mixed results: better on two easier examples, worse on the hardest one. Retain as a possible allocation variant. |',
        '| Compress negligible private-hand chance mass | Useful for selected complete tails: 21 remaining raises, 33/16 retained hands, 140 seconds, conditional gap bound 0.00784 pp. Not deployed in the handoff comparison. |',
        '| Treat local convergence as global strength | Rejected. Exact conditional BR checks and the belief-sensitivity diagnostic show why whole-game evaluation remains necessary. |',
        '', 'For clarity, HALF0 is belief-dependent: it mixes immediate CALL with the best one-action choice against an assumed subsequent CALL. It has no learned residual, but it still uses the PBS and compatible-hand probabilities.',
        '', 'The selected follow-up uses N006/HALF2/HALF4/GROW suffixes under the same N006 opening and fixed D1(N006). GROW has four 64-update selection passes, 10% added-edge budget, then a fresh 512-update final solve; the selected block is retained through play. Twenty-one local correctness tests plus three cache-merge tests pass, and an actual GPU whole-game smoke passed. The 64-stream-per-seat schedule is fixed before the fresh streams are examined. Pilot streams 0-15 are reported separately from fresh streams 16-63.',
        '', 'The initial 16-stream handoff study did not establish a whole-game improvement. Even a positive follow-up would still require an own-attacker assessment. A suffix-only test also leaves the opening optimized for its original continuation; it does not test a fully retrained opening/suffix system.',
        '', 'Progress is saved per trajectory, displayed on localhost:18810, and appended to this log every 16 scheduled streams. The small Markdown/figure files are synchronized to the laptop every five minutes. On completion, the coordinator reuses only verified compatible missing attacker-cache rows, then resumes the preserved N006 precision worker. Original models, scoring records and resumable training state remain intact.'
    ]))
print(json.dumps(dict(updated=str(REPORT),terminal_roots=len(tails),selection_roots=len(cost))))
