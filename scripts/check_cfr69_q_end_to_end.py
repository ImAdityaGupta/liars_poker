"""Check native grouping order and paired Q continuation tables."""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", default="baseline_uniform128")
    ap.add_argument("--candidates", nargs="*", default=[])
    ap.add_argument("--groups", action="store_true")
    args = ap.parse_args()
    if args.groups:
        lib = ctypes.CDLL("artifacts/cfr69_d1_score_pilot.so")
        group = lib.cfr69_stable_groups
        group.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                          ctypes.c_void_p, ctypes.c_void_p]
        group.restype = ctypes.c_int
        rng = np.random.default_rng(123)
        for count, support in ((0, 1), (10000, 1), (30000, 1000), (10000, 10000)):
            pool = rng.integers(0, 256, (support, 9), dtype=np.uint8)
            pool[:, 8] &= 31
            picked = rng.integers(support, size=count)
            packed = np.ascontiguousarray(pool[picked])
            hands = rng.integers(126, size=count, dtype=np.int64)
            first = np.empty(count, dtype=np.int32)
            inverse = np.empty(count, dtype=np.int32)
            n = group(packed.ctypes.data, hands.ctypes.data, count,
                      first.ctypes.data, inverse.ctypes.data)
            expected = {}
            expected_first = []
            expected_inverse = []
            for i, (bits, hand) in enumerate(zip(packed, hands)):
                key = (int.from_bytes(bits.tobytes(), "little"), int(hand))
                if key not in expected:
                    expected[key] = len(expected)
                    expected_first.append(i)
                expected_inverse.append(expected[key])
            np.testing.assert_array_equal(first[:n], expected_first)
            np.testing.assert_array_equal(inverse, expected_inverse)
        print("Native grouping preserves Python first occurrence and inverse mapping.")
    root = Path("artifacts/cfr69_q_end_to_end_20261024")
    if args.candidates:
        reference = np.load(root / args.reference / "values.npy")
        reports = []
        for tag in args.candidates:
            values = np.load(root / tag / "values.npy")
            assert values.shape == reference.shape
            difference = np.abs(values.astype(np.float32) - reference.astype(np.float32))
            report = {"reference": args.reference, "candidate": tag,
                      "entries": values.size,
                      "changed": int(np.count_nonzero(values != reference)),
                      "max_abs": float(difference.max())}
            print(json.dumps(report))
            reports.append(report)
            assert report["changed"] == 0, report
        (root / f"comparison_{args.reference}.json").write_text(
            json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
