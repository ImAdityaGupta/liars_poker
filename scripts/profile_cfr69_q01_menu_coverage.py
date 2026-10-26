"""Measure how much of the Q01 three-claim menu is visited by CFR+."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    path = Path("artifacts/cfr69_p2_nested_meta_20261023/solve_q01/checkpoint.pt")
    state = torch.load(path, map_location="cpu", weights_only=True)
    arrays = state["arrays"]
    out = {"iteration": int(state["iteration"])}
    for key in ("menu_regret", "menu_average"):
        tensor = arrays[key].reshape(52394, 126, -1)
        rows = (tensor != 0).any(dim=-1)
        roots = rows.any(dim=-1)
        n = rows.sum(dim=-1).numpy()
        out[key] = {
            "hand_rows_nonzero": int(rows.sum()),
            "hand_rows_total": int(rows.numel()),
            "public_roots_nonzero": int(roots.sum()),
            "public_roots_total": int(roots.numel()),
            "median_hands_per_root": float(np.median(n)),
            "p10_hands_per_root": float(np.quantile(n, .1)),
            "p90_hands_per_root": float(np.quantile(n, .9)),
            "roots_zero_by_index_block": [
                int((~roots[lo:hi]).sum())
                for lo, hi in ((0, 1000), (1000, 10000),
                               (10000, 30000), (30000, 52394))],
        }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
