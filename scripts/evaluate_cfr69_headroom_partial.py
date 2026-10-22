"""Quick paired whole-game check for completed headroom-target roots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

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
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--indices", type=int, nargs="+", required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    panel_doc = json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
    panel = [(int(x["c"]), int(x["r"])) for x in panel_doc["panels"]["100"]["roots"]]
    base, spec = load_policy(str(runner.B_PATH))
    opening = np.load(runner.P22_PATH).astype(np.float32)
    ordinary_rows = {}
    target_rows = {}
    roots = []
    for index in args.indices:
        c, r = panel[index]
        ordinary = np.load(args.source / "roots" / f"c{c:02d}_r{r:02d}" / "policy_P23.npy")
        targeted = np.load(args.target / "roots" / f"c{c:02d}_r{r:02d}" / "target_policy.npy")
        actions = runner.action_list(r, opening.shape[1])
        hid, row = runner.make_response_rows((c, r), actions, ordinary)
        ordinary_rows[hid] = row
        hid, row = runner.make_response_rows((c, r), actions, targeted)
        target_rows[hid] = row
        roots.append([c, r])
    runner.RUN = args.out
    ordinary_score, _ = runner.fresh_responder_score(None, spec, opening, ordinary_rows, base)
    runner.atomic_json(args.out / "ordinary_score.json", ordinary_score)
    print(json.dumps({"event": "ordinary_complete", "p1_win":
                      1 - ordinary_score["p2_win_probability"]}), flush=True)
    target_score, _ = runner.fresh_responder_score(None, spec, opening, target_rows, base)
    a = np.asarray(target_score["replicate_p1_payoffs"])
    b = np.asarray(ordinary_score["replicate_p1_payoffs"])
    delta = (a - b) / 2.0
    ci = [float(delta.mean() - 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))),
          float(delta.mean() + 1.96 * delta.std(ddof=1) / np.sqrt(len(delta)))]
    result = {"root_indices": args.indices, "roots": roots,
              "ordinary_own_d1": ordinary_score,
              "target_own_d1": target_score,
              "ordinary_p1_win": 1 - ordinary_score["p2_win_probability"],
              "target_p1_win": 1 - target_score["p2_win_probability"],
              "p1_win_difference": float(delta.mean()),
              "paired_difference_ci95": ci}
    runner.atomic_json(args.out / "evaluation.json", result)
    print(json.dumps({"event": "partial_evaluation_complete",
                      "ordinary_p1_win": result["ordinary_p1_win"],
                      "target_p1_win": result["target_p1_win"],
                      "difference": result["p1_win_difference"],
                      "paired_ci95": ci}), flush=True)


if __name__ == "__main__":
    main()
