"""Root selection and reference-policy checks for global meta rounds."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_cfr69_third_meta_round import reference_rows, select_roots
from scripts.build_cfr69_sparse_third_snapshot import normalize_saved_rows
from scripts.run_cfr69_guarded_first_response import solve_guarded


def test_each_round_gets_new_roots_and_revisits_saved_rows():
    discovery = {"results": {"D1": {"roots": [
        {"history": [0, 1, 2, 3], "mass": .4},
        {"history": [0, 1, 2, 4], "mass": .3},
        {"history": [0, 1, 2, 5], "mass": .2},
        {"history": [0, 1, 2, 68], "mass": .1},
    ]}}}
    known = {(0, 1, 2, 3), (4, 5, 6, 7)}
    new, refresh, _ = select_roots([discovery], known,
                                   {(0, 1, 2, 4)}, 1, -1)
    assert new == [(0, 1, 2, 5)]
    assert set(refresh) == known
    assert not set(new) & set(refresh)


def test_saved_response_is_the_reference_at_covered_root():
    class Overlay:
        roots = np.array([[0, 1, 2, 3]], dtype=np.int16)
        rows = np.zeros((1, 2, 7), dtype=np.float32)
    Overlay.rows[0, :, 0] = [.25, .75]
    Overlay.rows[0, :, 5] = [.75, .25]

    class BR:
        def _probs(self, history):
            raise AssertionError("Saved root must not fall back to B")

    result = reference_rows((0, 1, 2, 3), BR(), Overlay(), [-1, 4])
    np.testing.assert_allclose(result, [[.25, .75], [.75, .25]])


def test_snapshot_repairs_small_mass_drift_and_rejects_large_drift():
    raw = np.array([[.13986336, .85855992], [.25, .75]], np.float32)
    normalized, drift = normalize_saved_rows(raw, Path("example"))
    assert .0015 < drift < .0016
    np.testing.assert_allclose(normalized.sum(axis=1), 1, atol=1e-7)
    assert np.array_equal(raw[1], normalized[1])
    try:
        normalize_saved_rows(np.array([[.8, .1]], np.float32), Path("bad"))
    except ValueError:
        pass
    else:
        raise AssertionError("Large policy mass error was accepted")


def test_guarded_solver_keeps_normalized_rows_at_tiny_reach():
    values = np.array([[[[1.0]]], [[[0.0]]]], np.float32)
    chance = np.array([[1e-40]], np.float32)
    reference = np.array([[.3, .7]], np.float32)
    policy, entry, leaf = solve_guarded(
        values, chance, reference, np.array([0.0], np.float32),
        iterations=100, device="cpu")
    np.testing.assert_allclose(policy.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(entry.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(leaf.sum(axis=2), 1, atol=1e-6)


if __name__ == "__main__":
    test_each_round_gets_new_roots_and_revisits_saved_rows()
    test_saved_response_is_the_reference_at_covered_root()
    test_snapshot_repairs_small_mass_drift_and_rejects_large_drift()
    test_guarded_solver_keeps_normalized_rows_at_tiny_reach()
