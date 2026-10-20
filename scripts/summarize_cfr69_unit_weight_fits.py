"""Regret-fit diagnostics for the 69-claim unit-weight arms (Stage A and the overnight screen).

Read-only. Run on the first RTX 5090 trainer:
    ssh ... "/venv/main/bin/python -" < scripts/summarize_cfr69_unit_weight_fits.py
For each arm it prints depth-one scores, then medians per 1,000-iteration bin
(200 for the 1M-edge arm) of the regret loss and the before/after fit metrics
n, m, e and r per player, plus regret records and visited information sets.
The share of the gap closed by a fit is 1 - e/n.
"""
import json, os, statistics as st
base = "/root/liars_poker/artifacts"
runs = {"cfr69_regret_weight_stage_a_20261015": ("W1-8", "W1-42"),
        "cfr69_unit_weight_overnight_20261015": ("A9_E1M_F48", "A8_Q2", "A7_12_12", "A6_8_4", "A5_L6_F48",
                                                  "A4_F96", "A3_F48", "A2_L10", "A1_L6")}
scores = {}
for x in json.load(open(base + "/cfr69_unit_weight_overnight_20261015/depth1_results.json"))["results"]:
    if x.get("iteration") and x.get("snapshot", "").endswith("i"):
        scores[(x["arm"], x["iteration"])] = (round(x["exploitability_estimate"], 4), x["games_per_seat"])
for run, arms in runs.items():
    for arm in arms:
        t = os.path.join(base, run, arm, "training.jsonl")
        if not os.path.exists(t):
            continue
        bins = {}
        last = None
        for l in open(t):
            try:
                r = json.loads(l)
            except Exception:
                continue
            last = r
            i = r["iteration"]
            b = (i - 1) // 1000 * 1000 + 1000 if "E1M" not in arm else (i - 1) // 200 * 200 + 200
            m = r["regret_fit_metrics"]
            if not m or m[0] is None:
                continue
            bins.setdefault(b, []).append((r["regret_loss"][0], r["regret_loss"][1], m[0]["n"], m[0]["m"], m[0]["e"], m[0]["r"],
                                           m[1]["n"], m[1]["m"], m[1]["e"], m[1]["r"], r["regret_records"][0], r["regret_records"][1],
                                           m[0]["visited_infosets"], m[1]["visited_infosets"], r["measured_training_min"]))
        print(f"== {arm} last={last['iteration']} min={last['measured_training_min']:.1f}  scores:",
              {k[1]: v for k, v in scores.items() if k[0] == arm})
        print("   bin  loss0   loss1   | p0 n    m     e     r    | p1 n    m     e     r    | recs0 recs1 sets0 sets1")
        for b in sorted(bins):
            c = [st.median(col) for col in zip(*bins[b])]
            print(f"  {b:5d} {c[0]:.4f} {c[1]:.4f} | {c[2]:.3f} {c[3]:.3f} {c[4]:.3f} {c[5]:.2f} | {c[6]:.3f} {c[7]:.3f} {c[8]:.3f} {c[9]:.2f} | {c[10]:6.0f} {c[11]:6.0f} {c[12]:6.0f} {c[13]:6.0f}")
