"""Bounded candidate coverage and fresh, unrestricted tensor-D1 projection screen.

Masks affect only the target policy, including hypothetical D1 queries. Deal
weights/card removal and the attacker's legal action set remain unchanged.
Coverage is measured on actual trajectories, never on D1 planning nodes.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from liars_poker.serialization import load_policy
from liars_poker.eval.gpu_sampled_best_response import TensorD1Evaluator, counter_uniforms


CASES = [('nearest4', 4, False), ('nearest8', 8, False),
         ('nearest12', 12, False), ('family4', 4, True)]


class RestrictedEvaluator(TensorD1Evaluator):
    def __init__(self, policy, **kwargs):
        super().__init__(policy, **kwargs)
        self.candidates = {}
        for name, count, families in CASES:
            mask = self.legal.clone()
            for last in range(-1, self.k):
                legal = self.legal[last + 1, 1:].nonzero().flatten().tolist()
                keep = set(legal[:count])
                if families:
                    seen = set()
                    for claim in legal:
                        family = self.rules.claims[claim][0]
                        if family not in seen:
                            keep.add(claim)
                            seen.add(family)
                mask[last + 1, 1:] = False
                for claim in keep:
                    mask[last + 1, claim + 1] = True
            self.candidates[name] = mask
        self.case = None
        self.start_depth = 4
        self.coverage = {}
        self.collect = False
        self.selfplay = False

    def project(self, p, histories, case):
        allowed = self.candidates[case][self.last(histories) + 1]
        allowed = torch.where((histories.sum(1) >= self.start_depth)[:, None],
                              allowed, self.legal[self.last(histories) + 1])
        q = p.masked_fill(~allowed[:, None], 0)
        total = q.sum(-1, keepdim=True)
        # Explicit fallback for zero retained mass, though softmax targets
        # normally retain positive CALL mass. Never reintroduce excluded raises.
        return torch.where(total > 0, q / total.clamp_min(1e-30),
                           allowed[:, None] / allowed.sum(-1)[:, None, None])

    @torch.inference_mode()
    def probabilities(self, histories, actor):
        p = super().probabilities(histories, actor)
        return p if self.case is None else self.project(p, histories, self.case)

    def record(self, distribution, histories, actor, depth):
        key = f'{actor}:{depth}'
        row = self.coverage.setdefault(key, dict(seat=actor, depth=depth,
            decisions=0, raise_mass=0., excluded={n: 0. for n, _, _ in CASES}))
        row['decisions'] += len(histories)
        row['raise_mass'] += float(distribution[:, 1:].sum())
        for name, _, _ in CASES:
            keep = self.candidates[name][self.last(histories) + 1]
            row['excluded'][name] += float(distribution.masked_fill(keep, 0).sum())

    @torch.inference_mode()
    def play_draws(self, hands, uniforms, seat):
        hands = torch.as_tensor(hands, device=self.device, dtype=torch.long)
        uniforms = torch.as_tensor(uniforms, device=self.device, dtype=torch.float64)
        count = len(hands)
        histories = torch.zeros((count, self.k), device=self.device)
        belief = self.blockers[seat][hands].clone()
        belief /= belief.sum(1, keepdim=True)
        active = torch.arange(count, device=self.device)
        scores = torch.empty(count, device=self.device, dtype=torch.float64)
        for depth in range(self.k + 1):
            if not len(active):
                break
            actor = depth % 2
            if actor == seat and not self.selfplay:
                action = self.choose_actions(histories, hands, belief, seat, depth)
            else:
                unique, inverse = torch.unique(histories, dim=0, return_inverse=True)
                p = self.probabilities(unique, actor)[inverse].double()
                p /= p.sum(-1, keepdim=True)
                if actor == seat:
                    masses = p[torch.arange(len(hands), device=self.device), hands]
                else:
                    masses = (belief[:, :, None] * p).sum(1)
                if self.collect:
                    self.record(masses, histories, actor, depth)
                cumulative = masses.cumsum(1)
                action = (cumulative <= uniforms[active, depth, None] * cumulative[:, -1:]).sum(1).clamp_max(self.k)
                if actor != seat:
                    belief *= p.gather(2, action[:, None, None].expand(-1, p.shape[1], 1)).squeeze(2)
                    belief /= belief.sum(1, keepdim=True)
            terminal = action == 0
            if terminal.any():
                truth = self.truth[seat][hands[terminal]]
                last = self.last(histories[terminal])
                truth = truth.gather(2, last[:, None, None].expand(-1, truth.shape[1], 1)).squeeze(2)
                scores[active[terminal]] = (belief[terminal] * (1 - truth if actor == seat else truth)).sum(1)
            keep = ~terminal
            histories, hands, belief, active = (x[keep] for x in (histories, hands, belief, active))
            if len(active):
                histories[torch.arange(len(active), device=self.device), action[keep] - 1] = 1
        assert not len(active)
        result = scores.cpu().numpy()
        assert np.isfinite(result).all() and result.min() >= -1e-9 and result.max() <= 1 + 1e-9
        return result


def stats(x):
    x = np.asarray(x)
    mean = float(x.mean())
    half = float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))
    return dict(mean=mean, ci95=[mean - half, mean + half])


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--games', type=int, default=65536)
    ap.add_argument('--coverage-games', type=int, default=8192)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--inference-rows', type=int, default=65536)
    ap.add_argument('--depths', type=int, nargs='+', default=[4])
    args = ap.parse_args()
    torch.set_num_threads(2)
    if args.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    p, spec = load_policy(args.policy)
    p.device = torch.device(args.device)
    for model in (p.model_p1, p.model_p2):
        model.to(p.device).eval()
    e = RestrictedEvaluator(p, inference_rows=args.inference_rows)
    # Identical unmodified games versus the production implementation.
    draws = counter_uniforms(734, 0, 32, e.k + 2, 1)
    hands = torch.searchsorted(e.hand_cdf[1], torch.as_tensor(draws[:, 0].copy(), device=e.device))
    actual = e.play_draws(hands, draws[:, 1:], 1)
    expected = TensorD1Evaluator.play_draws(e, hands, draws[:, 1:], 1)
    np.testing.assert_allclose(actual, expected, atol=2e-7)
    result = dict(policy=args.policy, spec=spec.to_dict(), games_per_seat=args.games,
                  coverage_games_per_seat=args.coverage_games, seed=20261103,
                  attacker='fresh unrestricted D1; CALL planning horizon',
                  validation_max_error=float(np.max(np.abs(actual-expected))), scores={}, coverage={})
    kwargs = dict(games=args.games, seed=20261103, trajectory_batch_size=args.batch)
    e.collect = True
    baseline = e.sample_scores(**kwargs)
    result['coverage']['own_d1'] = e.coverage
    e.coverage = {}
    e.selfplay = True
    e.sample_scores(games=args.coverage_games, seed=20261104, trajectory_batch_size=args.batch)
    result['coverage']['selfplay'] = e.coverage
    e.collect = False
    e.selfplay = False
    for depth, name in [(0, None)] + [(d, n) for d in args.depths for n, _, _ in CASES]:
        t = time.monotonic()
        e.case, e.start_depth = name, depth
        score = baseline if name is None else e.sample_scores(**kwargs)
        key = 'original' if name is None else f'{name}_after{depth}'
        np.savez_compressed(out / f'{key}.npz', scores=score)
        # Columns are attacker seats: defender P1 faces attacker seat 1.
        result['scores'][key] = dict(p1=stats(1-score[:, 1]), p2=stats(1-score[:, 0]),
            gap=stats(score.sum(1)-1), gap_change_pp=stats(100*(score-baseline).sum(1)),
            seconds=time.monotonic()-t)
        result['elapsed_seconds'] = time.monotonic()-started
        write(out/'results.json', result)
        print(json.dumps(dict(case=key, **result['scores'][key])), flush=True)
    result['complete'] = True
    write(out/'results.json', result)


if __name__ == '__main__':
    main()
