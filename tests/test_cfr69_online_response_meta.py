"""Selection checks for one-root nested menu expansion."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_cfr69_online_response_meta import guard_scores


def test_validation_selects_only_uniformly_guarded_improvement():
    chance = np.full((2, 2), .25)
    reference = np.tile([1.0, 0.0], (2, 1))
    candidate = np.tile([0.0, 1.0], (2, 1))
    values = np.zeros((2, 2, 2, 3))
    values[1] = 1.0
    selected, rows = guard_scores(values, chance, reference, [candidate], 0.0)
    assert selected == 1
    assert rows[0]["eligible"]
    assert rows[0]["min_p2_hand_guard_margin"] > 0

    values[1, :, 1, :] = -1.0
    selected, rows = guard_scores(values, chance, reference, [candidate], 0.0)
    assert selected == 0
    assert not rows[0]["eligible"]


if __name__ == "__main__":
    test_validation_selects_only_uniformly_guarded_improvement()
