"""Evaluate the top-25 headroom overlay against its own fresh D1 responder."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.serialization import load_policy
from scripts import run_cfr69_guarded_first_response as runner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--target", type=Path, required=True)
    ap.add_argument("--roots", type=int, default=25)
    ap.add_argument("--timeout-hours", type=float, default=8.0)
    args = ap.parse_args()
    args.target.mkdir(parents=True, exist_ok=True)
    panel_doc = json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
    panel = [(int(x["c"]), int(x["r"])) for x in panel_doc["panels"]["100"]["roots"]]
    baseline_summary = args.source / "iteration_23" / "summary.json"
    target_summaries = [args.target / "roots" / f"c{c:02d}_r{r:02d}" /
                        "summary.json" for c, r in panel[:args.roots]]
    deadline = time.monotonic() + args.timeout_hours * 3600
    while not baseline_summary.exists() or not all(x.exists() for x in target_summaries):
        if time.monotonic() > deadline:
            raise TimeoutError("P23 baseline or target roots did not finish before deadline")
        ready = sum(x.exists() for x in target_summaries)
        print(json.dumps({"event": "waiting", "target_roots": ready,
                          "target_total": args.roots,
                          "baseline_ready": baseline_summary.exists()}), flush=True)
        time.sleep(30)

    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    base, spec = load_policy(str(runner.B_PATH))
    opening = np.load(runner.P22_PATH).astype(np.float32)
    rows = {}
    root_policies = {}
    for index, (c, r) in enumerate(panel):
        if index < args.roots:
            policy_path = args.target / "roots" / f"c{c:02d}_r{r:02d}" / "target_policy.npy"
        else:
            policy_path = args.source / "roots" / f"c{c:02d}_r{r:02d}" / "policy_P23.npy"
        policy = np.load(policy_path)
        hid, row = runner.make_response_rows((c, r), runner.action_list(r, opening.shape[1]), policy)
        rows[hid] = row
        root_policies[f"c{c:02d}_r{r:02d}"] = str(policy_path)

    # This compact table makes the response overlay usable without rerunning LPs.
    np.savez_compressed(args.target / "response_rows.npz",
                        **{str(hid): row for hid, row in rows.items()})
    runner.atomic_json(args.target / "manifest.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "opening_policy": str(runner.P22_PATH),
        "base_policy": str(runner.B_PATH),
        "root_policies": root_policies,
        "target_roots": args.roots,
        "ordinary_roots": len(panel) - args.roots,
        "evaluation": "fresh full-game D1 responder to composite P1 policy",
    })
    runner.RUN = args.target
    score, _ = runner.fresh_responder_score(None, spec, opening, rows, base)
    baseline = json.loads(baseline_summary.read_text(encoding="utf-8"))["responder"]
    target_p1_win = 1.0 - score["p2_win_probability"]
    baseline_p1_win = 1.0 - baseline["p2_win_probability"]
    a = np.asarray(score["replicate_p1_payoffs"], dtype=np.float64)
    b = np.asarray(baseline["replicate_p1_payoffs"], dtype=np.float64)
    paired_delta = (a - b) / 2.0
    paired_ci = [float(paired_delta.mean() - 1.96 * paired_delta.std(ddof=1) / np.sqrt(len(a))),
                 float(paired_delta.mean() + 1.96 * paired_delta.std(ddof=1) / np.sqrt(len(a)))]
    result = {"target_own_d1": score, "ordinary_p23_own_d1": baseline,
              "target_p1_win": target_p1_win,
              "ordinary_p23_p1_win": baseline_p1_win,
              "p1_win_difference": target_p1_win - baseline_p1_win,
              "paired_difference_ci95": paired_ci,
              "target_roots": args.roots,
              "replicates": len(a),
              "games_per_replicate": score["games_per_replicate"]}
    runner.atomic_json(args.target / "evaluation.json", result)
    print(json.dumps({"event": "evaluation_complete",
                      "target_p1_win": target_p1_win,
                      "ordinary_p23_p1_win": baseline_p1_win,
                      "difference": result["p1_win_difference"],
                      "paired_ci95": paired_ci}), flush=True)


if __name__ == "__main__":
    main()
