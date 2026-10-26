"""Render the 26 October documentation catch-up from saved JSON evidence only."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/experiments/69_claim"
ART = ROOT / "artifacts"
MARK = "## Outcome review recorded 26 October 2026"
PLAN = "2026-10-26_03-23-38_69_claim_hybrid_improvement_screen.md"


def read(name):
    return json.loads((ART / name).read_text(encoding="utf-8-sig"))


def score(v, ci):
    return f"{100*v:.4f}% [{100*ci[0]:.4f}, {100*ci[1]:.4f}]"


def change(v, ci):
    return f"{100*v:+.4f} [{100*ci[0]:+.4f}, {100*ci[1]:+.4f}]"


def append(name, body):
    p = DOC / name
    old = p.read_text(encoding="utf-8").split("\n" + MARK)[0].rstrip()
    notice = "> **26 October outcome review:** See [the results and interpretation below](#outcome-review-recorded-26-october-2026). Earlier launch/progress statements describe their dated stages.\n"
    if notice not in old:
        first, rest = old.split("\n", 1)
        old = first + "\n\n" + notice + rest
    p.write_text(old + "\n\n" + MARK + "\n\n" + body.strip() + "\n", encoding="utf-8")


def main():
    meta = read("documentation_audit_meta_results_20261026.json")
    neural = {name: read(f"documentation_audit_{name}_20261026.json")
              for name in ("both_fixed", "fixed_p1", "hybrid")}
    evidence = {"recorded_date": "2026-10-26", "meta_metrics": meta,
                "neural": {name: {"status": d["status"], "evaluations": d["evaluations"]}
                           for name, d in neural.items()}}
    evidence_path = ROOT / "docs/figures/cfr69_documentation_outcomes_20261026.json"
    evidence_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    source = ("Saved scores were re-read for this review; no new games were run. "
              "The [archived numerical evidence](../../figures/cfr69_documentation_outcomes_20261026.json) "
              "includes source metric paths and the neural publication records. "
              "Intervals below cover evaluation sampling, not training variability, "
              "continuation-table error or missed stronger attacks.\n\n")

    mrows = []
    for path, d in meta["M"].items():
        if not d.get("fresh_d1"):
            continue
        tag = Path(path).parent.name.replace("evaluation_", "").upper()
        v = d["fresh_d1"]
        snapshot = Path(d["snapshot"]).name
        mrows.append(f"| {tag} | {snapshot} | {score(v['p1_win'], v['p1_win_ci95'])} |")
    append("2026-10-23_06-16-00_69_claim_nested_m09_continuation.md", source + """
### Hypothesis and completed outcome

Adding fresh responders to the continuation menu should expose weaknesses in
the current early policy. Re-solving can then improve P1's first two decisions
while reusing all existing columns because its later policy remains B.
M09 and M10 both completed, using the final preceding snapshots and the growing
CFR+ schedule above. M training is now paused; M10 is the fixed P1 prefix used
by the later suffix experiments.

The table uses each round's saved **final whole-game evaluation**, all from
**P1's perspective**. It includes the preceding trajectory for context.
These are the original final-evaluator scores, not retrospectively substituted
scores from the later hybrid evaluator/seed. They should not be spliced into
one paired time series with those later measurements.

| Policy | Final snapshot | P1 wins against own fresh D1 [95% CI] |
|---|---|---|
""" + "\n".join(mrows) + """

The original final evaluations use 64 replicates of 8,192 games (524,288 games).
M01 and the within-round checkpoint curves are documented in the
[M-series comparison and trajectory report](2026-10-22_02-04-36_69_claim_nested_m02_policy_comparison.md).

M10's fixed-opponent evaluation (262,144 games per opponent) gives:

- Against B: **50.0871% P1 wins**, paired gain over the baseline **+0.2185 pp
  [0.0657, 0.3713]**.
- Against J: **52.7112%**, paired change **-0.7084 pp [-0.8571, -0.5598]**.
- Against always CALL: **61.0150%**, computed exactly over chance and openings.

### Interpretation and next step

The large gain occurred in the early menu expansions. The final M08-M10 scores
are close; these results do not establish a further improvement from the longer
M09/M10 solves. Fixed-J performance and fresh-D1 performance move differently,
so neither alone measures universal policy quality. Selecting M10 provides a
concrete completed prefix, not evidence that it strictly dominates every M08/M09
snapshot. Improving later play requires a different experiment because this
entire series retains B from P1's third decision.

The [hybrid screen](""" + PLAN + ") tests that later-play problem.\n")

    qrows = []
    for i in range(1, 10):
        base = f"artifacts/cfr69_p2_nested_meta_20261023/evaluation_q{i:02d}"
        opt = meta["Q"].get(base + "/optimized_early_d1/metrics.json")
        direct = meta["Q"].get(base + "/metrics.json", {}).get("FIRST_B")
        curve = meta["Q"].get(base + "/checkpoint_curve/snapshot_02000/metrics.json", {}).get("FIRST_B")
        if curve and (not direct or curve["games"] >= direct["games"]):
            direct = curve
        ds = score(1-direct["p1_win"], [1-direct["p1_win_ci95"][1], 1-direct["p1_win_ci95"][0]]) if direct else "Unavailable"
        os = score(opt["p2_win"], opt["p2_win_ci95"]) if opt else "Not completed in saved metrics"
        qrows.append(f"| Q{i:02d} | {os} | {ds} | {direct['games']:,} |")
    append("2026-10-23_11-56-00_69_claim_p2_three_claim_meta_loop.md", source + """
### Hypothesis and completed trajectory

Optimize P2's first decision against an expanding continuation menu, retaining
B at later decisions. The loop reached Q09 and was paused to investigate and
run the two-decision R series. The early performance discussion above predates
the [end-to-end allocation fix](2026-10-24_00-22-22_69_claim_q_end_to_end_optimization.md);
it should not be read as the final implementation's speed.

All entries below are **P2 win percentages**, higher is better. Each optimized
attack reoptimizes P1's early choices against that Q policy, then follows its
own frozen D1(Q) continuation. Its replay uses **524,288 games**. Direct D1
retains the weaker depth-one opening choice; use it as a separate diagnostic.

| Policy | Optimized early + own D1 [95% CI] | Direct own D1 [95% CI] | Direct-D1 games |
|---|---|---|---:|
""" + "\n".join(qrows) + """

Q09 has a published final policy and direct-D1 score, but no completed
optimized-early score in the files retrieved for this audit. Do not infer its
main diagnostic from continuation construction progress.

### Interpretation

Q02 initially regressed, then menu expansion improved the main diagnostic
from Q01's 41.7883% to Q08's 45.2109%. The late increments are small. This is
evidence of learning against the growing attacker family, not monotonic
improvement each round or exact exploitability convergence. The gap between
direct D1 and optimized early play is why we changed the main diagnostic.

The next hypothesis was that learning only P2's first decision constrained
progress. R therefore learned its first two decisions jointly. The
[matched Q/R panel and component ablations](2026-10-25_15-45-00_69_claim_qr_common_attack_and_p2_selection.md)
provide a fairer common-attacker comparison than comparing separately optimized
attackers alone. Its 32,768-game cross-play scores are a different measurement
from this 524,288-game trajectory.
""")

    rrows = []
    for i in range(1, 8):
        base = f"artifacts/cfr69_r_meta_20261024/evaluation_r{i:02d}"
        d = meta["R"][base + "/metrics.json"]
        opt = meta["R"].get(base + "/optimized_early_d1/metrics.json", {}).get("optimized_early_D1")
        os = score(opt["p2_win"], opt["p2_win_ci95"]) if opt else "Not completed"
        rrows.append(f"| R{i:02d} | {os} | {score(d['D1']['p2_win'], d['D1']['p2_win_ci95'])} | {score(d['M10']['p2_win'], d['M10']['p2_win_ci95'])} |")
    append("2026-10-24_16-57-57_69_claim_r_two_decision_meta_loop.md", source + """
### Hypothesis and completed trajectory

Jointly improving P2's first two decisions should address weaknesses that a
one-decision Q policy cannot repair. B remains the P2 suffix; the initial
continuation menu is B + CALL, then full D1 responders are added.

R01-R07 completed. The following D1(R07) column was paused at **286,336 /
864,501 histories** for neural suffix work. Thus R07 has no completed own
optimized-early diagnostic here. All percentages below are **P2 wins**.
Optimized-early scores use **65,536 games**; the saved direct-D1 and M10
scores use **16,384 games** each, with different round seeds.

| Policy | Optimized early + own D1 [95% CI] | Direct own D1 [95% CI] | Against M10 [95% CI] |
|---|---|---|---|
""" + "\n".join(rrows) + """

### Interpretation and selection

R01's 39.6307% against its optimized early attacker showed substantial exposed
weakness, despite attractive fixed-opponent scores. Subsequent rounds reached
roughly 48%; R05/R06 differences are within their sampling intervals. The
separate [matched Q/R panel](2026-10-25_15-45-00_69_claim_qr_common_attack_and_p2_selection.md)
found R05-R07 similar, and selected **R06** as the documented suffix-training
starting point because its own optimized attack was complete.

That common panel also shows why learning the second decision mattered:
against Q08's fixed optimized attack, R06 scores **48.752%**, but replacing
its second decision with B gives **45.036%**. This is concrete evidence that
the second table helps against that attacker. It does not imply R06 dominates
B or Q08 against every opponent, nor that changing either table preserves
the ranges for which the other was trained. Pure B's B/CALL-menu reference
above uses a different attacker and is not a matched exploitability baseline.
""")

    for name, filename, introduction, interpretation in [
        ("both_fixed", "2026-10-25_15-52-00_69_claim_m10_r06_neural_suffix_cfr.md",
         "Paused at update **1,267**; final published average **1,225**. These final routine evaluations use 16,384 games per cell, so the earlier paired 1,100 diagnostic remains the more informative test of the failure mechanism.",
         "The paired diagnostic above found improvement under the fixed opponent openings, but deterioration against unrestricted fresh D1. That supports the range/coverage hypothesis: learning only under two frozen prefixes did not produce a robust improvement against attacks that change early play. It motivated allowing P2 to adapt, rather than proving that suffix learning itself is useless."),
        ("fixed_p1", "2026-10-25_19-21-47_69_claim_fixed_m10_unrestricted_p2_neural_cfr.md",
         "Paused at update **4,157**; final published average **4,100**. All cells below use 65,536 paired deals against the baseline in this run. P1's baseline is M10+B; P2's baseline is B. P2 prefix_B means the frozen M10+B opponent, while P1 prefix_B is B in this particular run.",
         "P1 gained against fixed B and J, but its fresh-D1 change remained statistically unresolved and slightly negative at the last publication. Allowing a fully neural P2 to adapt did not produce the hoped-for clear P1 gain by 4,100. P2's poor standalone D1 score is contextual, not the phase's success criterion: it trains against restricted M10 early play. The successor uses updatable early P2 tables to test whether representing those strategically important choices explicitly helps."),
        ("hybrid", "2026-10-26_00-37-15_69_claim_hybrid_tabular_p2_neural_suffix.md",
         "The run remains active. This audit uses the last **fully completed** publication in the retrieved data: **2,600**; update 2,725 was partially evaluated when captured. All cells use 65,536 paired deals. Baselines are M10+B for P1 and R06+B for P2. P1 prefix_B means R06+B, and P2 prefix_B means M10+B.",
         "The main P1 fresh-D1 change is essentially zero within uncertainty. Small fixed-opponent gains and the separate high-sample frozen cross-play diagnostic show real suffix learning, but do not establish improved robustness. P2 improves against M10+B as intended, while its standalone D1 score worsens; that alone does not invalidate this restricted training objective. The next priority is the controlled averaging/root-allocation/regret-fit screen, rather than inferring that B is optimal or that simply continuing indefinitely will solve the plateau."),
    ]:
        done = [d for d in neural[name]["evaluations"] if not d.get("partial")]
        last = max(done, key=lambda d: d["iteration"])
        rows = []
        for label, d in last["metrics"].items():
            delta = change(d["delta_vs_baseline"], d["delta_ci95"]) if "delta_vs_baseline" in d else "Not recorded in this routine evaluation"
            rows.append(f"| {label} | {score(d['win'], d['ci95'])} | {delta} |")
        body = source + introduction + "\n\nScores are from the **seat named in the metric**, higher is better. Changes are percentage points.\n\n| Metric | Seat win rate [95% CI] | Paired change from same-run baseline [95% CI], pp |\n|---|---|---|\n" + "\n".join(rows)
        body += "\n\n### Interpretation and next decision\n\n" + interpretation
        body += f"\n\n[Concrete follow-up experiment plan]({PLAN}). "
        body += "The [frozen cross-play and recipe audit](2026-10-26_03-03-13_69_claim_hybrid_crossplay_and_recipe_audit.md) separates learned suffix improvement from fresh-responder performance.\n"
        append(filename, body)
    print("Updated six experiment reports and saved their numerical evidence.")


if __name__ == "__main__":
    main()
