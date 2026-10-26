"""Check saved third-decision rows before assembling a sparse snapshot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--start-sparse", type=Path, required=True)
    parser.add_argument("--blueprint", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--build-output", type=Path)
    args = parser.parse_args()

    context = None
    if args.blueprint is not None and args.snapshot is not None:
        from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
        from liars_poker.serialization import load_policy
        from scripts.cfr69_nested_handoff import (
            P1PrefixPolicy, counterfactual_pair_weights)
        from scripts.cfr69_sparse_third import SparseThirdDecisionOverlay
        from scripts.run_cfr69_third_meta_round import reference_rows

        policy, spec = load_policy(str(args.blueprint))
        br = BatchedLimitedBestResponse(policy, depth=1)
        prefix = P1PrefixPolicy.from_files(
            args.snapshot / "opening.npy", args.snapshot)
        overlay = SparseThirdDecisionOverlay.load(
            args.start_sparse, claim_count=br.k, hand_count=len(br.hands))
        context = (spec, br, prefix, overlay, counterfactual_pair_weights,
                   reference_rows)

    status = json.loads(args.status.read_text(encoding="utf-8"))
    metadata = json.loads((args.start_sparse / "metadata.json").read_text(
        encoding="utf-8"))
    artifacts = {tuple(item["root"]): Path(item["artifact"])
                 for item in metadata["sources"]}
    for item in status["roots"]:
        if item["accepted"]:
            artifacts[tuple(item["root"])] = Path(item["artifact"])

    bad = []
    worst = (0.0, None)
    for root, artifact in artifacts.items():
        rows = np.load(artifact / "response.npy", mmap_mode="r")
        sums = np.asarray(rows.sum(axis=1), dtype=np.float64)
        deviation = float(np.max(np.abs(sums - 1)))
        minimum = float(np.min(rows))
        maximum = float(np.max(rows))
        finite = bool(np.all(np.isfinite(rows)))
        if deviation > worst[0]:
            worst = (deviation, root)
        if not finite or minimum < -1e-7 or not np.allclose(sums, 1, atol=1e-5):
            bad_indices = np.flatnonzero(~np.isclose(sums, 1, atol=1e-5))
            reference_sums = {}
            if context is not None:
                spec, br, prefix, overlay, pair_weights, ref_rows = context
                chance, _ = pair_weights(spec, br.hands, prefix, root)
                actions = [-1, *range(root[-1] + 1, br.k)]
                reference = ref_rows(root, br, overlay, actions)
                reference_sums = {
                    int(i): {"reference_sum": float(reference[i].sum()),
                             "p1_hand_chance_mass": float(chance[i].sum())}
                    for i in bad_indices[:5]}
            bad.append({"root": root, "artifact": str(artifact),
                        "shape": rows.shape, "finite": finite,
                        "min": minimum, "max": maximum,
                        "max_sum_deviation": deviation,
                        "bad_rows": int(len(bad_indices)),
                        "reference": reference_sums,
                        "bad_row_details": [
                            {"hand": int(i), "sum": float(sums[i]),
                             "nonzero": [(int(j), float(rows[i, j]))
                                         for j in np.flatnonzero(rows[i])[:12]]}
                            for i in bad_indices[:5]]})
    print(json.dumps({"checked": len(artifacts), "bad_count": len(bad),
                      "worst_sum_deviation": worst[0],
                      "worst_root": worst[1], "bad": bad[:20]}, indent=2))
    if args.build_output is not None:
        if args.snapshot is None:
            parser.error("--build-output requires --snapshot")
        from scripts.build_cfr69_sparse_third_snapshot import build
        result = build(args.snapshot,
                       [artifacts[root] for root in sorted(artifacts)],
                       args.build_output)
        print(json.dumps({"built_snapshot": str(args.build_output),
                          "third_roots": result["third_roots"]}, indent=2))


if __name__ == "__main__":
    main()
