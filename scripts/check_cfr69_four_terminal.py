"""Check the final CALL after a path that raises through all 69 claims."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_cfr69_p2_four_claim import rollout


def next_raise(features):
    # Legal masking makes the next higher claim overwhelmingly preferred.
    logits = -100 * torch.arange(70, device='cuda', dtype=torch.float32)
    logits[0] = -1e9
    return logits[None].expand(len(features), -1).clone()


engine = SimpleNamespace(device='cuda', n_claims=69, responder=None,
                         truth=torch.ones((69, 126, 126), device='cuda', dtype=torch.bool),
                         hand_features=torch.zeros((126, 6), device='cuda'),
                         claim_indices=torch.arange(69, device='cuda'),
                         model=[next_raise, next_raise])
for shared in (0, 1):
    values = rollout(engine, np.array([0, 1, 2, 3]), np.array([0]), np.array([1]),
                     np.full((1, 69), .5, np.float32), shared_replicas=shared)
    assert np.allclose(values, 1), (shared, values)
    values = rollout(engine, np.array([0, 1, 2, 68]), np.array([0]), np.array([1]),
                     np.full((1, 69), .5, np.float32), shared_replicas=shared)
    assert np.allclose(values, -1), (shared, values)
print('Final CALL and payoff parity checks passed, including shared draws.')
