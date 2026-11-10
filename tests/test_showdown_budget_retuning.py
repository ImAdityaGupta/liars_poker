from scripts.run_showdown_publication_loop import budget_retune_needed


def test_budget_increase_retunes_once():
    assert not budget_retune_needed(True, 2_000_000, 1_000_000)
    assert budget_retune_needed(True, 4_000_000, 2_000_000)
    assert budget_retune_needed(True, 8_000_000, 4_000_000)
    assert not budget_retune_needed(True, 8_000_000, 8_000_000)
    assert not budget_retune_needed(True, 4_000_000, 8_000_000)
    assert not budget_retune_needed(False, 8_000_000, 4_000_000)
