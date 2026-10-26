"""Freeze local third-decision solve artifacts into one playable sparse table."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.cfr69_nested_handoff import expand_local_response
from scripts.cfr69_sparse_third import SparseThirdDecisionOverlay


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def normalize_saved_rows(rows: np.ndarray, artifact: Path,
                         max_drift: float = .002) -> tuple[np.ndarray, float]:
    """Repair small float32 mass drift, but reject materially invalid policies."""
    rows = np.asarray(rows, dtype=np.float32)
    if not np.all(np.isfinite(rows)) or np.any(rows < -1e-7):
        raise ValueError(f"Invalid response probabilities: {artifact}")
    sums = rows.sum(axis=1, keepdims=True)
    drift = float(np.max(np.abs(sums - 1)))
    if np.any(sums <= 0) or drift > max_drift:
        raise ValueError(f"Response row mass drift {drift:.6g}: {artifact}")
    return np.maximum(rows, 0) / sums, drift


def build(snapshot: Path, local_artifacts: list[Path], output: Path,
          device: str = "cpu") -> dict:
    opening = np.load(snapshot / "opening.npy", mmap_mode="r")
    n, k = opening.shape
    early = np.load(snapshot / "response.npy", mmap_mode="r")
    if early.shape != (k * (k - 1) // 2, n, k + 1):
        raise ValueError("Early response table does not match opening")
    roots, rows, sources = [], [], []
    for artifact in local_artifacts:
        summary = json.loads((artifact / "summary.json").read_text(encoding="utf-8"))
        root = tuple(int(c) for c in summary["root"])
        if len(root) != 4:
            raise ValueError(f"Not a P1 third-decision root: {artifact}")
        local = np.load(artifact / "response.npy")
        if local.shape[0] != n:
            raise ValueError(f"P1 hand count differs: {artifact}")
        local, drift = normalize_saved_rows(local, artifact)
        roots.append(root)
        rows.append(expand_local_response(root, summary["actions"], local, k))
        sources.append({"artifact": str(artifact), "root": list(root),
                        "response_sha256": digest(artifact / "response.npy"),
                        "max_row_mass_drift": drift,
                        "audit_passed": summary.get("audit_passed"),
                        "saved_response_candidate":
                        summary.get("saved_response_candidate")})
    overlay = SparseThirdDecisionOverlay(
        np.asarray(roots, dtype=np.int16).reshape(-1, 4),
        np.asarray(rows, dtype=np.float32).reshape(-1, n, k + 1),
        claim_count=k, hand_count=n, device=device)
    output.mkdir(parents=True, exist_ok=True)
    overlay.save(output)
    metadata = {"early_snapshot": str(snapshot), "opening_sha256":
                digest(snapshot / "opening.npy"), "response_sha256":
                digest(snapshot / "response.npy"), "third_roots": len(roots),
                "sources": sources,
                "third_roots_sha256": digest(output / "third_roots.npy"),
                "third_response_sha256": digest(output / "third_response.npy")}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2),
                                           encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--local-response", action="append", type=Path,
                        default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.snapshot, args.local_response, args.output),
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
