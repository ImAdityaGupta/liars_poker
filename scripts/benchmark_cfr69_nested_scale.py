"""Isolated 5090 throughput probes for tabular nested solving components."""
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

from liars_poker.algo.action_value_baseline import action_value_model
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout
from scripts.run_cfr69_start_depth3_pilot import rollout_three_claim_prefix


def timed(fn, repeats: int = 4) -> list[float]:
    fn()
    torch.cuda.synchronize()
    result = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        result.append(time.perf_counter() - start)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--q-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda")
    payload = torch.load(args.q_model, map_location="cpu", weights_only=True)
    q = action_value_model(payload["input_dim"], payload["action_dim"],
                           payload["hidden_size"]).to(device).eval()
    q.load_state_dict(payload["state_dict"])
    engine = BatchedOpeningRollout(str(args.blueprint), "cuda")
    rng = np.random.default_rng(17)
    output: dict = {"q_path": str(args.q_model), "q_input_dim": payload["input_dim"],
                    "q_output_dim": payload["action_dim"], "q_hidden": payload["hidden_size"],
                    "q": [], "rollout": [], "updates": []}
    with torch.inference_mode():
        for count in (1024, 8192, 32768, 65536):
            inputs = torch.rand((count, payload["input_dim"]), device=device)
            seconds = timed(lambda: q(inputs), repeats=6)
            output["q"].append({"rows": count, "seconds": seconds,
                                "rows_per_second": count / np.median(seconds)})
        for count in (1024, 8192, 32768):
            h0 = rng.integers(0, 126, size=count, dtype=np.uint8)
            h1 = rng.integers(0, 126, size=count, dtype=np.uint8)
            claims = np.tile(np.array([[0, 1, 2]], dtype=np.uint8), (count, 1))
            uniforms = rng.random((count, engine.n_claims), dtype=np.float32)
            seconds = timed(lambda: rollout_three_claim_prefix(
                engine, h0, h1, claims, uniforms), repeats=3)
            output["rollout"].append({"rows": count, "seconds": seconds,
                                      "rows_per_second": count / np.median(seconds)})

        # One CFR iteration: aggregate sampled increments by infoset, then clip.
        # This is the same tensor shape as the full P1 first-response table.
        hand_count = 126
        public_count = 69 * 68 // 2
        legal_width = 70
        row_count = public_count * hand_count
        regrets = torch.zeros((row_count, legal_width), device=device)
        for count in (8192, 65536, 262144):
            indices = torch.randint(row_count, (count,), device=device)
            updates = torch.randn((count, legal_width), device=device)
            summed = torch.zeros_like(regrets)
            def update() -> None:
                summed.zero_()
                summed.index_add_(0, indices, updates)
                regrets.add_(summed).clamp_min_(0)
            seconds = timed(update, repeats=5)
            output["updates"].append({"records": count, "seconds": seconds,
                                      "records_per_second": count / np.median(seconds)})
    output["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
