"""Export pure B's first P2 reply into the same table format as Q snapshots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout
from scripts.run_cfr69_nested_table_first import fallback_policy_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)

    engine = BatchedOpeningRollout(str(args.blueprint), "cuda")
    claims = np.arange(engine.n_claims, dtype=np.uint8)[:, None]
    first = fallback_policy_rows(engine, 1, claims).cpu().numpy().astype(np.float32)
    shape = (engine.n_claims, len(engine.hands), engine.n_claims+1)
    if first.shape != shape or not np.allclose(first.sum(-1), 1, atol=1e-6):
        raise ValueError(f"Invalid exported B first-reply table: {first.shape}")
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "p2_first.npy", first)
    (args.output / "complete.json").write_text(json.dumps({
        "source": str(args.blueprint), "p2_suffix": "B", "shape": shape,
        "description": "Pure B; first reply copied from B network"}, indent=2),
        encoding="utf-8")
    print(json.dumps({"output": str(args.output), "shape": shape}))


if __name__ == "__main__":
    main()
