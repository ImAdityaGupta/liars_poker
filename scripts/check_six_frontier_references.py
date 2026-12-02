"""Small frozen-reference adapter gate; does not launch any local search."""
import time
import torch
from scripts.pbs55_runtime import game55
from scripts.six_frontier_references import load
from scripts.pbs_six_frontier_study import OUT, atomic


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    d, t, _ = game55('cuda')
    reports = []
    for panel in ('H152', '2x2_50'):
        start = time.perf_counter()
        ps, identity, _ = load(panel, d, t)
        worst = 0.
        for seat, histories in ((0, [0, 3, 6, 12]), (1, [1, 2, 4, 8])):
            batch = ps[seat].tensor_probabilities(histories, seat)
            assert batch.shape == (len(histories), 246, 70)
            assert bool(torch.isfinite(batch).all()) and float(batch.min()) >= 0
            torch.testing.assert_close(batch.sum(-1), torch.ones_like(batch[..., 0]), rtol=2e-5, atol=2e-6)
            for i, history in enumerate(histories):
                assert ps[seat].opening.covers(history)
                single = ps[seat].opening.rows(history).to(batch)
                error = float((single - batch[i]).abs().max())
                worst = max(worst, error)
                torch.testing.assert_close(single, batch[i], rtol=2e-5, atol=2e-6)
                last = history.bit_length() - 1
                if last < 0:
                    assert float(batch[i, :, 0].abs().max()) == 0
                else:
                    assert float(batch[i, :, 1:last+2].abs().max()) == 0
        reports.append(dict(panel=panel, passed=True, seconds=time.perf_counter()-start,
                            max_batch_difference=worst, identity=identity))
        del ps
        torch.cuda.empty_cache()
    atomic(OUT/'reference_policy_checks.json', reports)


if __name__ == '__main__':
    main()
