"""Report saved D1 behavioral diagnostics; no policy evaluation or training."""
import json
from pathlib import Path
import statistics

BASE=Path('artifacts/pbs_d1_behavior_20261118')
DOC=Path('docs/experiments/showdown_rank6/2026-11-18_15-00-00_n006_d1_behavior_and_range_mismatch.md')


def main():
    p1=json.loads((BASE/'p1.json').read_text())
    p2=json.loads((BASE/'p2.json').read_text())
    # Freeze to the first 55 complete streams in each seat for this report.
    rows=[r for r in json.loads((BASE/'samples.json').read_text()) if r['game']<55]
    def avg(rr,key):return statistics.mean(r[key] for r in rr)
    summary={}
    for seat in (0,1):
        rr=[r for r in rows if r['seat']==seat]
        live=[r for r in rr if not r['prefix_done']]
        fourth=[r for r in live if not r['fourth_call']]
        v=[r['exact_opening_controlled'] for r in rr]
        half=1.96*statistics.stdev(v)/(len(v)**.5)
        summary[f'p{seat+1}']=dict(n=len(rr),prefix_active=len(live),fourth_raise=len(fourth),
            win=100*statistics.mean(v),ci95=[100*(statistics.mean(v)-half),100*(statistics.mean(v)+half)],
            opponent_tv=avg(fourth,'opponent_posterior_tv_after_fourth'),
            actual_call=avg(fourth,'call_win_actual'),assumed_call=avg(fourth,'call_win_assumed'),
            call_mae=avg(fourth,'call_value_abs_error'),
            model_omitted=avg(fourth,'compression_model_omitted'),
            actual_omitted=avg(fourth,'compression_actual_omitted'))
    def pct(x):return f'{100*x:.3f}%'
    def ci(z):return f"{z['win']:.3f}% [{z['ci95'][0]:.3f}, {z['ci95'][1]:.3f}]"
    parts=['# What D1(N006) actually does',
        '## Main conclusions',
        '- N006 opens high card 97.573% of the time. D1 almost never calls; it usually jumps to a pair or two pair.',
        '- N006 P1 calls on its second decision in 25.903% of all games, winning only 30.090% of those calls. This describes the branch; it does not establish that raising instead would be better.',
        '- With this same first D1 response followed by forced CALLs, P1 scores 52.1745% exactly. Allowing D1 to keep responding reduces the observed score to about 37.4%. The large deterioration therefore requires its subsequent responses.',
        '- The first subsequent resolve assumes opponent ranges very different from those induced by this fixed attacker. On the saved P1 handoffs, the implied CALL values are often badly underestimated. More depth with unchanged beliefs need not repair that.',
        '- P2\'s approximately 48% score is less reassuring than it looks: D1 opens high, many games end early, and an already-computed stronger restricted opening attacker scores P2 at 46.6983%.',
        '## Method and checks',
        'CPU-only inspection, about 14 seconds per audit pass using two threads on VM61054688. The active GPU comparison was not paused. No new attacker queries, games, fitting, or policy changes. Source: `scripts/audit_pbs_d1_behavior.py`; saved JSON under `artifacts/pbs_d1_behavior_20261118`.',
        'Early probabilities integrate every compatible deal and every private opening iterate through the saved realization moments. The first D1 choices are reconstructed exactly; all 16 cached P2 first-response tables match. All 385 cached P1 second-decision tables also match the exact reconstruction. These are checks of choices for every hand in each table, not just the played hand.',
        'The reconstructed handoff history and both range vectors also match 48 saved production solver inputs (47 in the fixed 55-per-seat report, plus one subsequently completed stream). Replayed terminal scores agree within 9.4e-9; the tiny discrepancy comes from float32 policy normalization before the production float64 scoring reduction.',
        'Later diagnostics use the first 55 completed N006 confirmation streams per seat. They are descriptive and reuse existing evaluation data. The actual scoring joint is used only for diagnosis, never supplied to the defender or attacker. Neither party is given the other player\'s cards or the private scoring iterate.',
        '## Exact opening behavior',
        '| Quantity | N006 defending as P1 | N006 defending as P2 |',
        '|---|---:|---:|',
        f"| High-card opening | {pct(p1['opening_families']['RankHigh'])} by N006 | {pct(p2['d1_opening_families']['RankHigh'])} by D1 |",
        f"| Defender calls on its first opportunity to call | {pct(p1['p1_second_call_mass'])} | {pct(p2['defender_first_call_mass'])} |",
        f"| Defender wins conditional on that call | {pct(p1['p1_win_p1_second_call_mass']/p1['p1_second_call_mass'])} | {pct(p2['defender_win_first_call_mass']/p2['defender_first_call_mass'])} |",
        f"| Survives three raises without a forced terminal call | {pct(p1['survival_three_raises'])} | {pct(p2['survival_three_raises'])} |",
        'The two call rows occur at different public plies: action 3 for P1, action 2 for P2. The survival row is before action 4, not the probability of reaching a later resolve.',
        '### D1 when it is P2: response to N006\'s opening',
        '| Family | Probability over all games |','|---|---:|']
    parts += [f'| {k} | {pct(v)} |' for k,v in p1['p2_first_families'].items()]
    parts += ['The single most common response is **Pair:6, 23.517% of all games**. This is an information-set strategy: its choice depends on its own hand and the observed opening, with hidden defender hands and iterates integrated out.',
        'An observed pattern is high card -> pair 6 -> two pair involving 6 -> a further raise. For example, after `RankHigh:1 -> Pair:6 -> TwoPair:6,3`, the cached attacker frequently chooses `Trips:3` or `TwoPair:6,4`, depending on its hand.',
        '### D1 when it is P1: its opening',
        '| Family | Probability over all games |','|---|---:|']
    parts += [f'| {k} | {pct(v)} |' for k,v in p2['d1_opening_families'].items() if k!='CALL']
    parts += ['There are **no high-card openings**. This one-step opening objective omits the benefit of starting low and exploiting several later responses. The older exact optimized-two-decision calculation found a stronger legal attack; the current 48% cannot certify that P2 is comparably robust.',
        '## What happens when the attacker keeps responding?',
        '| Defender | Same D1 early choices, then forced CALL | Actual receding D1, saved streams [95% CI] |',
        '|---|---:|---:|',
        f"| P1 | {p1['exact_restricted_score']:.4f}% | {ci(summary['p1'])} |",
        f"| P2 | {p2['fixed_d1_early_then_call_score']:.4f}% | {ci(summary['p2'])} |",
        'The sampled column uses a second unbiased control on the same records: exact known opening-to-CALL mean plus the sampled full-game minus forced-CALL residual, retaining only post-prefix action corrections. This is a diagnostic rescore, not additional independent evidence; the dashboard\'s original estimator remains unchanged.',
        f"P1 loses approximately {p1['exact_restricted_score']-summary['p1']['win']:.2f} percentage points when D1 is allowed to continue choosing responses. P2 changes by only {p2['fixed_d1_early_then_call_score']-summary['p2']['win']:.2f} points in this sample.",
        '## Beliefs at the first handoff',
        'For each nonterminal fourth raise we replay its sampling from the saved RNG state and reproduce the resolver\'s range update. For every possible defender hand, compare (a) its opponent posterior under the actual fixed D1 choices with (b) the posterior implied by the resolver\'s carried likelihood vector and deck blockers. Average over the actual defender-hand probabilities. This does not compare an independent approximation with an unconditioned joint distribution.',
        '| Diagnostic on fourth-raise positions | P1 | P2 |','|---|---:|---:|',
        f"| Sampled positions | {summary['p1']['fourth_raise']} | {summary['p2']['fourth_raise']} |",
        f"| Mean conditional opponent total-variation distance | {pct(summary['p1']['opponent_tv'])} | {pct(summary['p2']['opponent_tv'])} |",
        f"| Mean CALL win value under actual D1 posterior | {pct(summary['p1']['actual_call'])} | {pct(summary['p2']['actual_call'])} |",
        f"| Mean CALL win value under assumed posterior | {pct(summary['p1']['assumed_call'])} | {pct(summary['p2']['assumed_call'])} |",
        f"| Mean absolute per-hand CALL-value error | {pct(summary['p1']['call_mae'])} | {pct(summary['p2']['call_mae'])} |",
        'The P2 CALL calculation here is a counterfactual range diagnostic at the boundary, where P1 acts next; P1\'s calculation is its immediate legal decision. These rows are conditional diagnostics, not whole-game win rates or an estimate of a policy that always calls.',
        '### Concrete P1 examples',
        '| Public sequence | CALL value against D1 | CALL value under resolver beliefs |',
        '|---|---:|---:|']
    examples=sorted([r for r in rows if r['seat']==0 and 'call_value_abs_error' in r],key=lambda r:-r['call_value_abs_error'])[:4]
    for r in examples:
        parts.append(f"| {' -> '.join(r['prefix_claims']+[r['fourth_action']])} | {pct(r['call_win_actual'])} | {pct(r['call_win_assumed'])} |")
    parts += ['These aggregate values integrate possible hands on each sampled public/private-search path. They do not claim every own hand should call, nor that the defender always raises on these paths. Low per-branch outcome rates also do not by themselves prove an action is suboptimal.',
        '**Interpretation:** the carried beliefs assume actions came from the local solved opponent strategy. D1 is deliberately a different strategy. This is not, by itself, a Bayes implementation bug: equilibrium beliefs can differ from an arbitrary deviator\'s actual range. But approximate continuation values and unguarded later solves can make this deviation exploitable. The very large CALL-value discrepancies are evidence to investigate range robustness, rather than assuming more iterations on the same local game will fix it.',
        '## Implication for hand compression',
        'The 0.01% omitted-mass guarantee is conditional on the search PBS. It is not a guarantee under arbitrary opponent play. Recomputing the proposed support on these saved first handoffs found one P1 stream (25) where the actual D1 conditional deal mass lay entirely outside the retained rectangle, despite less than 0.01% omitted modeled mass. The full-hand fallback keeps the policy legal; this particular stream was won, so this is not evidence that compression caused the observed loss. Uniform uncompressed HALF4 also scored only about 39%.',
        'This is a useful limitation to retain when increasing pruning: preservation under the assumed PBS and robustness against strategic deviations are separate questions.',
        '## What this suggests next',
        '1. Treat the low P1 score as a confirmed weakness against repeated responses, not just a wide-CI artifact. The alternative exact-opening control agrees with the original score.',
        '2. Preserve the distinction between improving the frozen opening and improving the suffix. All current compact variants retain the same high-card-heavy opening and first response.',
        '3. Investigate robust handoff values/ranges and safety constraints using these concrete decision problems. Feeding the known D1 range to the deployed policy would train an exploiter and would not answer the general-policy question.',
        '4. Do not infer that P2 is solved from its easier D1 score: a stronger early attacker already produces a lower score without any new continuation solves.',
        'No new experiment was launched by this audit. The existing compact comparison continues unchanged.']
    DOC.write_text('\n\n'.join(parts)+'\n',encoding='utf8')
    # Adjacent Markdown table rows should be contiguous.
    text=DOC.read_text(encoding='utf8').replace('|\n\n|','|\n|')
    DOC.write_text(text,encoding='utf8')
    (BASE/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
