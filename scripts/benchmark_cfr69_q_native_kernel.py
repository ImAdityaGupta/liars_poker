"""Compare fused native depth-one scores with current NumPy float64 scores."""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
import subprocess
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/native/cfr69_d1_score.cpp"
LIBRARY = ROOT / "artifacts/cfr69_d1_score_pilot.so"


def load_native():
    LIBRARY.parent.mkdir(exist_ok=True)
    if not LIBRARY.exists() or LIBRARY.stat().st_mtime < SOURCE.stat().st_mtime:
        subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC",
                        "-march=native", str(SOURCE), "-o", str(LIBRARY)],
                       check=True)
    function = ctypes.CDLL(str(LIBRARY)).cfr69_d1_scores
    function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                         ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                         ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                         ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    function.restype = None
    return function


def numpy_scores(rows, claims, hands, reach, blockers, truth, last):
    n, k = truth.shape[1:]
    bw = blockers[hands] * reach[None, :]
    values = np.empty((len(hands), len(claims) + 1), np.float64)
    values[:, 0] = np.einsum("hn,hn->h", bw, ~truth[hands, :, last])
    S = np.stack(rows)
    true = truth[hands][:, :, claims]
    call_value = np.einsum("hn,mn,hnm->hm", bw, S[:, :, 0], true)
    left = (bw[:, :, None] * (~truth[hands])).reshape(len(hands), n * k)
    right = S[:, :, 1:].reshape(len(claims), n * k)
    values[:, 1:] = call_value + left @ right.T
    return values


def native_scores(function, rows, claims, hands, reach, blockers, truth, last):
    pointers = np.asarray([row.ctypes.data for row in rows], dtype=np.uint64)
    claims = np.ascontiguousarray(claims, dtype=np.int32)
    hands = np.ascontiguousarray(hands, dtype=np.int32)
    result = np.empty((len(hands), len(claims) + 1), np.float64)
    function(pointers.ctypes.data, claims.ctypes.data, len(claims),
             hands.ctypes.data, len(hands), reach.ctypes.data,
             blockers.ctypes.data, truth.ctypes.data, last,
             truth.shape[1], truth.shape[2], result.ctypes.data)
    return result


def main() -> None:
    rng = np.random.default_rng(21)
    n, k, last = 126, 69, 39
    claims = np.arange(last + 1, last + 9, dtype=np.int32)
    reach = rng.random(n).astype(np.float64)
    blockers = rng.random((n, n)).astype(np.float64)
    truth = rng.integers(0, 2, (n, n, k), dtype=np.uint8).astype(bool)
    policies = rng.random((len(claims), n, k + 1), dtype=np.float32)
    for j, claim in enumerate(claims):
        policies[j, :, 1:int(claim) + 2] = 0
    policies /= policies.sum(axis=2, keepdims=True)
    rows = [np.ascontiguousarray(row) for row in policies]
    function = load_native()
    for count in (1, 2, 8, 32, 126):
        hands = np.arange(count, dtype=np.int32)
        expected = numpy_scores(rows, claims, hands, reach, blockers, truth, last)
        actual = native_scores(function, rows, claims, hands, reach, blockers,
                               truth, last)
        repeats = 100 if count <= 8 else 20
        started = time.perf_counter()
        for _ in range(repeats):
            numpy_scores(rows, claims, hands, reach, blockers, truth, last)
        numpy_s = (time.perf_counter() - started) / repeats
        started = time.perf_counter()
        for _ in range(repeats):
            native_scores(function, rows, claims, hands, reach, blockers,
                          truth, last)
        native_s = (time.perf_counter() - started) / repeats
        print(json.dumps({"hands": count, "numpy_seconds": numpy_s,
                          "native_seconds": native_s,
                          "speedup": numpy_s / native_s,
                          "max_abs_error": float(np.max(np.abs(actual - expected))),
                          "choice_changes": int(np.count_nonzero(
                              actual.argmax(axis=1) != expected.argmax(axis=1)))}),
              flush=True)


if __name__ == "__main__":
    main()
