"""Export per-iteration regret-fit logs of the 69-claim unit-weight arms (read-only).

Run on the first RTX 5090 trainer; writes gzip JSON lines to stdout:
    ssh ... "cd /root/liars_poker/artifacts && /venv/main/bin/python -" \
        < scripts/export_cfr69_regret_fit_logs.py > docs/data/cfr69_regret_fit_logs_20261015.jsonl.gz

The first line holds the field names. Each later line is one iteration of one arm:
the mean regret-fit minibatch loss per player, the before/after fit metrics
n, m, e and r per player, regret records and visited information sets per player,
the regret-fit and whole-iteration seconds and measured training minutes. If an
arm logs within-fit step losses (``regret_step_losses``), they are included too.
"""

import gzip
import json
import os
import sys

RUNS = {"cfr69_regret_weight_stage_a_20261015": ("W1-8", "Wsqrt-8", "W1-42"),
        "cfr69_unit_weight_overnight_20261015": ("A9_E1M_F48", "A8_Q2", "A7_12_12", "A6_8_4", "A5_L6_F48",
                                                  "A4_F96", "A3_F48", "A2_L10", "A1_L6")}
FIELDS = ["arm", "iteration", "loss_p1", "loss_p2", "n_p1", "m_p1", "e_p1", "r_p1", "n_p2", "m_p2", "e_p2",
          "r_p2", "records_p1", "records_p2", "infosets_p1", "infosets_p2", "regret_fit_s", "iteration_s",
          "measured_min", "step_losses"]

out = gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb")
out.write((json.dumps({"fields": FIELDS}) + "\n").encode())
for run, arms in RUNS.items():
    for arm in arms:
        path = os.path.join(run, arm, "training.jsonl")
        if not os.path.exists(path):
            continue
        with open(path) as handle:
            for line in handle:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                metrics = r.get("regret_fit_metrics") or [None, None]
                if metrics[0] is None or metrics[1] is None:
                    continue
                m1, m2 = metrics
                row = [arm, r["iteration"], r["regret_loss"][0], r["regret_loss"][1],
                       m1["n"], m1["m"], m1["e"], m1["r"], m2["n"], m2["m"], m2["e"], m2["r"],
                       r["regret_records"][0], r["regret_records"][1],
                       m1["visited_infosets"], m2["visited_infosets"],
                       r["timing"]["regret_training_s"], r["iteration_s"], r["measured_training_min"],
                       r.get("regret_step_losses")]
                out.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
out.close()
