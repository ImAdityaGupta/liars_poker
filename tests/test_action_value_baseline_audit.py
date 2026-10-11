from itertools import combinations
from types import SimpleNamespace

import numpy as np

from scripts.audit_cfr_plus_18_action_value_baseline import variance_summary


def test_without_replacement_variance_matches_enumeration():
    policy = SimpleNamespace(k=6)
    values = np.array([[0.0, 0.8, 0.6, 0.4, 0.2, -0.3, -0.5]])
    probabilities = np.array([[0.0, 0.3, 0.25, 0.2, 0.1, 0.1, 0.05]])
    legal = np.ones_like(values, dtype=bool)
    observed = variance_summary(
        policy, values, probabilities, legal,
        np.zeros_like(values), np.array([-1]),
    )
    priority = (1, 2)
    remainder = (3, 4, 5, 6)
    rollout_variance = sum(
        probabilities[0, claim] ** 2 * (1 - values[0, claim] ** 2)
        / (1 if claim in priority else 0.5)
        for claim in range(1, 7)
    )
    true_mean = sum(probabilities[0, claim] * values[0, claim] for claim in range(1, 7))
    possible_means = [
        sum(probabilities[0, claim] * values[0, claim] for claim in priority)
        + 2 * sum(probabilities[0, claim] * values[0, claim] for claim in sample)
        for sample in combinations(remainder, 2)
    ]
    np.testing.assert_allclose(np.mean(possible_means), true_mean)
    selection_variance = np.mean((np.array(possible_means) - true_mean) ** 2)
    np.testing.assert_allclose(
        observed["zero"]["mean_conditional_value_variance"],
        rollout_variance + selection_variance,
    )
    np.testing.assert_allclose(
        observed["oracle"]["mean_conditional_value_variance"], rollout_variance,
    )
