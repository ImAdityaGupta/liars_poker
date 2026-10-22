"""Small, read-only probe of frozen responder equivalence on new panel roots."""
from __future__ import annotations

import argparse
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
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.benchmark_cfr69_first_response_leaves import run_prefix
from scripts import run_cfr69_guarded_first_response as runner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="+", default=["1,12", "10,24", "8,29"])
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--options", nargs="+", default=["R0", "R1", "R2", "R3"],
                        choices=["R0", "R1", "R2", "R3", "R0_first_only"])
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(0)

    opening = np.load(runner.P22_PATH)
    panel = [(int(x["c"]), int(x["r"])) for x in
             json.loads(runner.PANEL_PATH.read_text())["panels"]["100"]["roots"]]
    base, spec = load_policy(str(runner.B_PATH))
    base.device = torch.device("cuda")
    base.model_p1.to(base.device)
    base.model_p2.to(base.device)
    base.eval()
    rows_by_option = {"R0": {}}
    for iteration in (1, 2, 3):
        rows_by_option[f"R{iteration}"] = runner.saved_response_rows(
            Path("artifacts/cfr69_guarded_first_response_v2_20261020"), panel,
            {root: runner.action_list(root[1], 69) for root in panel}, iteration)
    engine = BatchedOpeningRollout(str(runner.B_PATH), "cuda")
    engine.batch_responder = True
    engine.responder_history_batch_size = 32
    pairs, _ = deal_distribution(spec, runner.OverlayResponder(base, opening, {}).hands)
    rng = np.random.default_rng(args.seed)
    report = {"rows_per_root": args.rows, "roots": []}
    for root_text in args.roots:
        c, r = map(int, root_text.split(","))
        supported = pairs[opening[pairs[:, 0], c] > 0]
        chosen = supported[rng.integers(len(supported), size=args.rows)]
        h0 = chosen[:, 0].astype(np.uint8)
        h1 = chosen[:, 1].astype(np.uint8)
        a = rng.integers(r + 1, 69, size=args.rows, dtype=np.uint8)
        uniforms = rng.random((args.rows, 69), dtype=np.float32)
        root_report = {"root": [c, r], "saved_source_rows_here": {
            name: ((1 << c) | (1 << r)) in rows for name, rows in rows_by_option.items()},
            "options": {}}
        results = {}
        for name in args.options:
            source = "R0" if name == "R0_first_only" else name
            responder = runner.OverlayResponder(base, opening, rows_by_option[source],
                                                cache_size=300_000)
            engine.responder = responder
            engine.later_choices = {}
            first_only = name in ("R3", "R0_first_only")
            started = time.perf_counter()
            values = run_prefix(engine, h0, h1, c, r, a, uniforms, first_only)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            results[name] = values
            root_report["options"][name] = {
                "seconds": elapsed,
                "network_rows": responder.network_rows,
                "choice_count": len(engine.later_choices),
                "mode": "first_only" if first_only else "full",
            }
            print(json.dumps({"root": [c, r], "option": name,
                              **root_report["options"][name]}), flush=True)
        for left, right in (("R1", "R0"), ("R2", "R0"), ("R3", "R0_first_only")):
            if left in results and right in results:
                root_report[f"max_abs_difference_{left}_{right}"] = float(
                    np.max(np.abs(results[left] - results[right])))
        report["roots"].append(root_report)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
