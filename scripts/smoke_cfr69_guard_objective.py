"""Small payoff game that checks the constrained LP's payoff direction."""
import numpy as np

from scripts.test_cfr69_guard_objective import entered_values, solve_constrained


def main() -> None:
    values = np.zeros((2, 2, 2, 2), dtype=np.float32)
    values[1, 0] = 1.0
    values[1, 1] = -1.0
    chance = np.full((2, 2), 0.25)
    blueprint = np.asarray([[1.0, 0.0], [1.0, 0.0]])
    candidate, details = solve_constrained(
        values, chance, np.zeros(2), 0.0, 30.0)
    assert np.allclose(entered_values(values, chance, blueprint), 0.0)
    assert candidate[0, 1] > 0.999
    assert candidate[1, 0] > 0.999
    assert np.allclose(entered_values(values, chance, candidate), 0.5)
    # When the objective trades value between P2 hands, only the guarded LP
    # must preserve the reference for each hand separately.
    trade = np.zeros((2, 2, 2, 1), dtype=np.float32)
    trade[1, :, 0, 0] = 1.0
    trade[1, :, 1, 0] = -1.0
    skew_chance = np.asarray([[.375, .125], [.375, .125]])
    guarded, _ = solve_constrained(trade, skew_chance, np.zeros(2), 0.0, 30.0)
    unguarded, _ = solve_constrained(trade, skew_chance, np.zeros(2), 0.0, 30.0,
                                     enforce_guard=False)
    assert np.allclose(entered_values(trade, skew_chance, guarded), 0.0)
    assert np.allclose(entered_values(trade, skew_chance, unguarded), [1.0, -1.0])
    print(details)


if __name__ == "__main__":
    main()
