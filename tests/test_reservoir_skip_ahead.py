"""Distribution checks for the profiling reservoir sampler."""

import random
import unittest
import math

import numpy as np

from scripts.reservoir_skip_ahead import skip_ahead_source_rows


class SkipAheadSamplerTests(unittest.TestCase):
    def test_small_reservoir_inclusion(self):
        capacity = 4
        incoming = 16
        repetitions = 20_000
        counts = np.zeros(capacity + incoming, dtype=np.int64)
        for seed in range(repetitions):
            values = np.arange(capacity)
            slots, sources = skip_ahead_source_rows(
                capacity, capacity, incoming, random.Random(seed)
            )
            values[slots] = capacity + sources
            counts[values] += 1
        expected = repetitions * capacity / (capacity + incoming)
        chi_square = np.square(counts - expected).sum() / expected
        self.assertLess(chi_square, 45)

    def test_large_seen_acceptance_rate_and_chunking(self):
        seen = 80_000_000_000
        capacity = 8_000_000
        count = 508_204
        rng = random.Random(19)
        slots, sources = skip_ahead_source_rows(seen, capacity, count, rng)
        self.assertEqual(len(slots), len(sources))
        self.assertTrue(np.all(np.diff(sources) > 0))
        self.assertTrue(np.all((slots >= 0) & (slots < capacity)))
        self.assertTrue(np.all((sources >= 0) & (sources < count)))

        samples = [
            skip_ahead_source_rows(seen, capacity, count, random.Random(seed))
            for seed in range(200)
        ]
        acceptance_counts = [len(slots) for slots, _ in samples]
        expected = count * capacity / seen
        self.assertLess(abs(np.mean(acceptance_counts) - expected), 2)
        bins = np.histogram(np.concatenate([slots for slots, _ in samples]),
                            bins=40, range=(0, capacity))[0]
        expected_per_bin = bins.sum() / len(bins)
        chi_square = np.square(bins - expected_per_bin).sum() / expected_per_bin
        self.assertLess(chi_square, 70)

        rng = random.Random(101)
        skip_ahead_source_rows(seen, capacity, 100_000, rng)
        saved_state = rng.getstate()
        expected_slots, expected_sources = skip_ahead_source_rows(
            seen + 100_000, capacity, count - 100_000, rng
        )
        restored_rng = random.Random()
        restored_rng.setstate(saved_state)
        actual_slots, actual_sources = skip_ahead_source_rows(
            seen + 100_000, capacity, count - 100_000, restored_rng
        )
        self.assertTrue(np.array_equal(actual_slots, expected_slots))
        self.assertTrue(np.array_equal(actual_sources, expected_sources))

    def test_large_seen_first_event_probability(self):
        seen = 80_000_000_000
        capacity = 8_000_000
        count = 10_000
        trials = 10_000
        empty = sum(
            len(skip_ahead_source_rows(seen, capacity, count, random.Random(seed))[0]) == 0
            for seed in range(trials)
        )
        expected_survival = math.exp(sum(
            math.log1p(-capacity / (seen + offset))
            for offset in range(1, count + 1)
        ))
        self.assertLess(abs(empty / trials - expected_survival), 0.02)


if __name__ == "__main__":
    unittest.main()
