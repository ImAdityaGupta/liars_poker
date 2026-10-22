"""Check copied frozen continuation labels, hashes, and complete sibling groups."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    args = ap.parse_args()
    manifest = json.loads((args.directory / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files_sha256"].items():
        actual = sha256((args.directory / name).read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"Hash mismatch: {name}")
    states = np.load(args.directory / "states.npz")
    h0, h1, claims = (states[key] for key in ("h0", "h1", "claims"))
    source, group_id = states["source"], states["group_id"]
    n = len(h0)
    if not (len(h1) == len(claims) == len(source) == len(group_id) == n
            == manifest["states"]):
        raise AssertionError("State arrays have inconsistent lengths")
    if not (np.all(claims[:, 0] < claims[:, 1]) and
            np.all(claims[:, 1] < claims[:, 2]) and
            np.all(claims[:, 2] < 69)):
        raise AssertionError("Invalid public claim triple")
    if not (np.count_nonzero(source == 0) == manifest["mixed"] and
            np.count_nonzero(source == 1) == manifest["uniform"] and
            np.count_nonzero(source == 2) == manifest["sibling_leaves"]):
        raise AssertionError("Stratum sizes differ from manifest")
    labels = [np.load(args.directory / f"labels_{i}.npy") for i in (0, 1)]
    for label in labels:
        if label.shape != (n, 2) or not np.isfinite(label).all() or np.max(np.abs(label)) > 1.00001:
            raise AssertionError("Invalid B/J rollout label")
    group_root = states["group_root"]
    if len(group_root) != manifest["sibling_groups"]:
        raise AssertionError("Sibling group count differs")
    if np.any(group_id[source != 2] != -1):
        raise AssertionError("Non-sibling leaf assigned to an action group")
    for group, (c, r) in enumerate(group_root):
        selected = np.flatnonzero(group_id == group)
        expected = np.arange(int(r) + 1, 69)
        if (len(selected) != len(expected) or
                not np.all(claims[selected, 0] == c) or
                not np.all(claims[selected, 1] == r) or
                not np.array_equal(claims[selected, 2], expected) or
                not np.all(h0[selected] == states["group_h0"][group]) or
                not np.all(h1[selected] == states["group_h1"][group])):
            raise AssertionError(f"Incomplete P1 action group {group}")
    summary = {"states": n, "sibling_groups": len(group_root),
               "independent_B_RMSE": float(np.sqrt(np.mean((labels[0][:, 0] -
                                                          labels[1][:, 0]) ** 2))),
               "independent_J_RMSE": float(np.sqrt(np.mean((labels[0][:, 1] -
                                                          labels[1][:, 1]) ** 2)))}
    summary["by_source"] = {}
    for code, name in ((0, "mixed"), (1, "uniform"), (2, "sibling")):
        mask = source == code
        difference = labels[0][mask].astype(np.float64) - labels[1][mask]
        summary["by_source"][name] = {
            "count": int(mask.sum()),
            "independent_B_RMSE": float(np.sqrt(np.mean(difference[:, 0] ** 2))),
            "independent_J_RMSE": float(np.sqrt(np.mean(difference[:, 1] ** 2))),
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
