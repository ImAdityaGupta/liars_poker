"""Paired whole-game depth-one scores for constrained guard-objective policies."""
from __future__ import annotations

import argparse
import gc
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


def save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    temporary.replace(path)


def paired_gain(a: dict, b: dict) -> dict:
    first = np.asarray(a["replicate_p1_payoffs"], dtype=np.float64)
    second = np.asarray(b["replicate_p1_payoffs"], dtype=np.float64)
    gains = (second - first) / 2.0
    se = gains.std(ddof=1) / np.sqrt(len(gains))
    return {"p1_win_gain": float(gains.mean()),
            "approx_95_ci": [float(gains.mean() - 1.96 * se),
                             float(gains.mean() + 1.96 * se)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=4)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    parser.add_argument("--replicates", type=int, default=16)
    parser.add_argument("--games", type=int, default=8192)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runner.RUN = args.out
    runner.EVAL_REPS = args.replicates
    runner.EVAL_GAMES = args.games
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    panel = [(int(item["c"]), int(item["r"])) for item in
             json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
             ["panels"]["100"]["roots"]]
    opening = np.load(runner.P22_PATH).astype(np.float32)
    base, spec = load_policy(str(runner.B_PATH))
    base.device = torch.device("cuda")
    base.model_p1.to(base.device)
    base.model_p2.to(base.device)
    base.eval()
    by_root = {root: runner.action_list(root[1], opening.shape[1]) for root in panel}
    previous = runner.saved_response_rows(args.source, panel, by_root, args.iteration)
    candidate = {}
    for c, r in panel:
        policy = np.load(args.candidate / "roots" / f"c{c:02d}_r{r:02d}" /
                         "policy_guard_objective.npy")
        hid, row = runner.make_response_rows((c, r), by_root[(c, r)], policy)
        candidate[hid] = row
    save_json(args.out / "manifest.json", {
        "source": str(args.source), "candidate": str(args.candidate),
        "iteration": args.iteration, "alphas": args.alphas,
        "replicates": args.replicates, "games_per_replicate": args.games,
        "opponent": "fresh full-game depth-one responder per candidate",
        "same_deals_and_rng_seeds": True,
    })
    scores = {}
    for alpha in [0.0, *args.alphas]:
        name = f"alpha_{alpha:.2f}"
        target = args.out / f"score_{name}.json"
        if target.exists():
            score = json.loads(target.read_text(encoding="utf-8"))
        else:
            rows = {hid: ((1 - alpha) * previous[hid] + alpha * candidate[hid])
                    .astype(np.float32) for hid in previous}
            score, responder = runner.fresh_responder_score(
                None, spec, opening, rows, base)
            save_json(target, score)
            del responder, rows
            gc.collect()
            torch.cuda.empty_cache()
        scores[name] = score
        result = {"policy": name, "p2_win_probability": score["p2_win_probability"]}
        if alpha:
            result["paired_vs_alpha_0"] = paired_gain(scores["alpha_0.00"], score)
        save_json(args.out / "summary.json", {"scores": scores,
                                               "latest": result})
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
