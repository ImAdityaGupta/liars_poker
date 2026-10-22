"""Collect a frozen first-only depth-one responder to the guard-objective LP policy.

This adds one new continuation option without changing the paused source run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from liars_poker.serialization import load_policy
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from scripts import run_cfr69_guarded_first_response as runner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    args.out.mkdir(parents=True, exist_ok=True)
    runner.RUN = args.out
    panel = [(int(x["c"]), int(x["r"])) for x in
             json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
             ["panels"]["100"]["roots"]]
    if args.end_index is None:
        args.end_index = len(panel)
    opening = np.load(runner.P22_PATH).astype(np.float32)
    base, _ = load_policy(str(runner.B_PATH))
    base.device = torch.device("cuda")
    base.model_p1.to(base.device)
    base.model_p2.to(base.device)
    base.eval()
    base_br = BatchedLimitedBestResponse(base, depth=1)
    rows = {}
    digest = hashlib.sha256()
    for c, r in panel:
        path = args.candidate / "roots" / f"c{c:02d}_r{r:02d}" / "policy_guard_objective.npy"
        policy = np.load(path)
        hid, full = runner.make_response_rows((c, r), runner.action_list(r, base_br.k), policy)
        rows[hid] = full
        digest.update(path.read_bytes())
    name = "R5"  # R5 means LP-candidate responder here; there is no source P05.
    start_hash = hashlib.sha256(
        (hashlib.sha256(runner.P22_PATH.read_bytes()).hexdigest() +
         hashlib.sha256((runner.B_PATH / "metadata.json").read_bytes() +
                        (runner.B_PATH / "blobs.npz").read_bytes()).hexdigest()).encode()
    ).hexdigest()
    source_hash = runner.responder_source_hash(start_hash, name, rows, first_only=True)
    runner.atomic_json(args.out / "manifest.json", {
        "candidate": str(args.candidate), "candidate_policy_sha256": digest.hexdigest(),
        "option": name, "meaning": "fresh depth-one P2 response to LP candidate at first P2 suffix decision, then B",
        "menu_mode": "first_only", "value_replicates": runner.VALUE_REPS,
        "responder_source_hash": source_hash, "roots": len(panel),
    })
    responder = runner.OverlayResponder(base, opening, rows, cache_size=300_000)
    engine = runner.menu_engine(name, runner.B_PATH, opening, responder=responder)
    selected = panel[args.start_index:args.end_index]
    for index, (c, r) in enumerate(selected, 1):
        runner.collect_root(c, r, name, engine, base_br, opening, args.out,
                            seed_offset=50000, source_hash=source_hash)
        runner.atomic_json(args.out / "status.json", {
            "stage": "collecting" if index < len(selected) else "complete",
            "completed_roots": index, "selected_roots": len(selected),
            "start_index": args.start_index, "end_index": args.end_index,
            "last_root": [c, r],
        })
        print(json.dumps({"completed_roots": index, "total_roots": len(selected),
                          "root": [c, r]}), flush=True)


if __name__ == "__main__":
    main()
