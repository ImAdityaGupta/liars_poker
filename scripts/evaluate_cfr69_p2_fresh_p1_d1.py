"""Fresh receding depth-one P1 responder against B, J, or exported nested P2.

For the nested P2 menu, marginalize the hidden fixed continuation option given
P2's own prior actions. This supplies a genuine behavioral P2 policy to the
P1 responder; exposing the menu choice would give P1 illicit information.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.infoset import CALL
from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.cfr69_nested_responder_source import responder_snapshot
from scripts.evaluate_cfr69_nested_first import load_snapshot
from scripts.run_cfr69_guarded_first_response import OverlayResponder


class FrozenP2:
    def __init__(self, blueprint: Path, j_policy: Path, name: str,
                 export: Path, run_root: Path):
        base, spec = load_policy(str(blueprint))
        self.spec, self.encoder, self.device = spec, base.encoder, torch.device('cuda')
        self.name = name
        self.engine = {'B': BatchedOpeningRollout(str(blueprint), 'cuda'),
                       'J': BatchedOpeningRollout(str(blueprint), 'cuda', opponent=str(j_policy))}
        self.n, self.k = len(self.engine['B'].hands), self.engine['B'].n_claims
        self.first = self.menu = self.options = None
        self.responders = {}
        self.responder_rows = {}
        self.triple_index = None
        if name == 'FIRST_B':
            self.first = np.load(export/'p2_first.npy', mmap_mode='r')
            if self.first.shape != (self.k, self.n, self.k+1):
                raise ValueError('P2 first-reply export has wrong shape')
        if name == 'M03':
            self.first = np.load(export/'p2_first.npy', mmap_mode='r')
            self.menu = np.load(export/'p2_menu.npy', mmap_mode='r')
            self.options = json.loads((export/'manifest.json').read_text(encoding='utf-8'))['options']
            lookup = np.full((self.k, self.k, self.k), -1, np.int32)
            for i, (c, r, a) in enumerate(combinations(range(self.k), 3)):
                lookup[c, r, a] = i
            self.triple_index = lookup
            for option in self.options:
                if not option.startswith('R'):
                    continue
                index = int(option[1:])
                snapshot = responder_snapshot(run_root, index)
                source, _ = load_policy(str(blueprint))
                source.device = torch.device('cuda')
                source.model_p1.to('cuda'); source.model_p2.to('cuda'); source.eval()
                opening, rows = load_snapshot(snapshot, self.n, self.k)
                self.responders[option] = OverlayResponder(source, opening, rows,
                                                            cache_size=10000)
                self.responder_rows[option] = {}

    def prefetch(self, hids: list[int]) -> None:
        """Batch R-option choices at all queried and ancestral menu decisions."""
        if self.name != 'M03':
            return
        needed = set()
        for hid in hids:
            claims = [i for i in range(self.k) if (hid >> i) & 1]
            if len(claims) < 3 or len(claims) % 2 != 1:
                continue
            for length in range(3, len(claims)+1, 2):
                needed.add(sum(1 << claim for claim in claims[:length]))
        for option, responder in self.responders.items():
            cache = self.responder_rows[option]
            missing = [hid for hid in needed if hid not in cache]
            for at in range(0, len(missing), 32):
                chunk = missing[at:at+32]
                histories = np.repeat(np.asarray(chunk, dtype=object), self.n)
                hands = np.tile(np.arange(self.n), len(chunk))
                choices = responder.depth_one_choices_many(histories, hands, 1,
                                                            history_batch_size=32)
                for i, history in enumerate(chunk):
                    row = np.zeros((self.n, self.k+1), np.float32)
                    selected = choices[i*self.n:(i+1)*self.n]
                    row[np.arange(self.n), np.where(selected == CALL, 0, selected+1)] = 1
                    cache[history] = row

    def option_rows(self, option: str, hid: int) -> np.ndarray:
        if option == 'Call':
            row = np.zeros((self.n, self.k+1), np.float32)
            row[:, 0] = 1
            return row
        if option.startswith('R'):
            cache = self.responder_rows[option]
            if hid not in cache:
                self.prefetch([hid])
            return cache[hid]
        return self.model_rows(option, hid)

    @lru_cache(maxsize=6000)
    def model_rows(self, option: str, hid: int) -> np.ndarray:
        engine = self.engine[option]
        history = np.asarray([i for i in range(self.k) if (hid >> i) & 1], np.int64)
        h = torch.zeros((self.n, self.k), device='cuda')
        h[:, history] = 1
        with torch.inference_mode():
            x = torch.cat((engine.hand_features, h), 1)
            logits = engine.model[1](x)
            if len(history):
                logits[:, 1:int(history[-1])+2] = -torch.inf
            else:
                logits[:, 0] = -torch.inf
            return torch.softmax(logits, 1).cpu().numpy()

    @lru_cache(maxsize=10000)
    def probabilities_for_hid(self, hid: int) -> np.ndarray:
        claims = [i for i in range(self.k) if (hid >> i) & 1]
        if self.name == 'FIRST_B':
            if len(claims) == 1:
                return np.asarray(self.first[claims[0]])
            return self.option_rows('B', hid)
        if self.name != 'M03':
            return self.option_rows(self.name, hid)
        if len(claims) == 1:
            return np.asarray(self.first[claims[0]])
        if len(claims) < 3 or len(claims) % 2 != 1:
            # These histories are never opponent decision nodes for P1 BR.
            return self.option_rows('B', hid)
        c, r, a = claims[:3]
        prior = np.asarray(self.menu[self.triple_index[c, r, a]], np.float64).copy()
        for length in range(3, len(claims), 2):
            earlier = sum(1 << claim for claim in claims[:length])
            observed = claims[length]
            for col, option in enumerate(self.options):
                prior[:, col] *= self.option_rows(option, earlier)[:, observed+1]
        total = prior.sum(axis=1, keepdims=True)
        weights = np.divide(prior, total, out=np.zeros_like(prior), where=total > 0)
        row = np.zeros((self.n, self.k+1), np.float64)
        for col, option in enumerate(self.options):
            row += weights[:, col, None] * self.option_rows(option, hid)
        impossible = total[:, 0] <= 0
        if impossible.any():
            row[impossible] = self.option_rows('B', hid)[impossible]
        return row.astype(np.float32)


class CustomBatchedBR(BatchedLimitedBestResponse):
    def _fetch(self, hids: list[int]) -> None:
        todo = [hid for hid in dict.fromkeys(hids) if hid not in self._probs]
        self.opponent.prefetch(todo)
        for hid in todo:
            if hid not in self._probs:
                self._probs.put(hid, self.opponent.probabilities_for_hid(hid))


def score(policy: FrozenP2, games: int, batch: int, seed: int,
          progress_path: Path | None = None) -> dict:
    br = CustomBatchedBR(policy, depth=1, cache_size=8000)
    pairs, weights = deal_distribution(policy.spec, br.hands)
    truth = np.stack(br.truth)
    rng = np.random.default_rng(seed)
    results = []
    started = time.perf_counter()
    for at in range(0, games, batch):
        count = min(batch, games-at)
        sampled = pairs[rng.choice(len(pairs), size=count, p=weights)]
        h0, h1 = sampled[:, 0], sampled[:, 1]
        draw = rng.random((count, policy.k), dtype=np.float32)
        active = np.arange(count)
        hids = np.zeros(count, dtype=object)
        last = np.full(count, -1, np.int16)
        mass = np.ones(count, np.float64)
        payoff = np.zeros(count, np.float64)
        for depth in range(policy.k+1):
            if not len(active):
                break
            if depth % 2 == 0:
                choices = br.depth_one_choices_many(hids[active], h0[active], 0,
                                                    history_batch_size=16)
                called = choices == CALL
                ids = active[called]
                if len(ids):
                    payoff[ids] += mass[ids] * np.where(
                        truth[last[ids], h0[ids], h1[ids]], -1, 1)
                active = active[~called]
                if not len(active):
                    break
                claims = choices[~called]
            else:
                rows = np.empty((len(active), policy.k+1), np.float32)
                for hid in set(hids[active]):
                    chosen = np.flatnonzero(hids[active] == hid)
                    rows[chosen] = policy.probabilities_for_hid(int(hid))[h1[active[chosen]]]
                payoff[active] += mass[active] * rows[:, 0] * np.where(
                    truth[last[active], h0[active], h1[active]], 1, -1)
                mass[active] *= 1-rows[:, 0]
                continuing = (mass[active] >= 1e-12) & (last[active] < policy.k-1)
                active = active[continuing]
                if not len(active):
                    break
                raised = rows[continuing, 1:]
                threshold = draw[active, depth] * raised.sum(axis=1)
                claims = (np.cumsum(raised, axis=1) <= threshold[:, None]).sum(axis=1).clip(
                    0, policy.k-1)
            for idx, claim in zip(active, claims):
                if claim <= last[idx]:
                    raise AssertionError('Illegal simulated raise')
                hids[idx] = int(hids[idx]) | (1 << int(claim))
                last[idx] = claim
        results.append(payoff)
        if progress_path is not None:
            partial = np.concatenate(results)
            partial_win = float((1+partial.mean())/2)
            partial_se = float(partial.std(ddof=1)/(2*np.sqrt(len(partial)))) if len(partial) > 1 else 0
            progress_path.write_text(json.dumps({
                'policy': policy.name, 'games': at+count, 'target_games': games,
                'p1_win': partial_win,
                'p1_win_ci95': [partial_win-1.96*partial_se,
                                partial_win+1.96*partial_se],
                'elapsed_seconds': time.perf_counter()-started,
                'p2_policy_cache': policy.probabilities_for_hid.cache_info()._asdict()},
                indent=2), encoding='utf-8')
        if at % (batch*4) == 0:
            print(json.dumps({'policy': policy.name, 'games': at+count,
                              'total': games, 'seconds': time.perf_counter()-started,
                              'br_network_rows': br.network_rows}), flush=True)
    values = np.concatenate(results)
    win = float((1+values.mean())/2)
    se = float(values.std(ddof=1)/(2*np.sqrt(len(values))))
    return {'p1_win': win, 'p1_win_ci95': [win-1.96*se, win+1.96*se],
            'games': games, 'elapsed_seconds': time.perf_counter()-started,
            'br_network_rows': br.network_rows,
            'p2_policy_cache': policy.probabilities_for_hid.cache_info()._asdict()}


def score_first_b_batched(blueprint: Path, snapshot: Path, games: int,
                          batch: int, seed: int,
                          progress_path: Path | None = None,
                          responder_snapshot: Path | None = None) -> dict:
    """GPU whole-game rollout; P1 re-plans, P2 uses its saved reply then B."""
    from scripts.build_cfr69_p2_p1_d1_column import FirstReplyBPolicy

    opponent = FirstReplyBPolicy(
        blueprint, responder_snapshot or snapshot, prefetch_histories=128)
    responder = CustomBatchedBR(opponent, depth=1, cache_size=8000)
    engine = opponent.engine
    engine.responder = responder
    engine.batch_responder = True
    engine.responder_history_batch_size = 32
    first_table = torch.as_tensor(
        np.array(np.load(snapshot / 'p2_first.npy', mmap_mode='r')), device='cuda')
    opening_choices = responder.depth_one_choices_many(
        [0] * opponent.n, np.arange(opponent.n), 0, history_batch_size=32)
    if np.any(opening_choices < 0):
        raise AssertionError('P1 opening responder produced a CALL')
    pairs, weights = deal_distribution(opponent.spec, responder.hands)
    rng = np.random.default_rng(seed)
    results = []
    started = time.perf_counter()
    for at in range(0, games, batch):
        count = min(batch, games-at)
        sampled = pairs[rng.choice(len(pairs), size=count, p=weights)]
        h0 = sampled[:, 0].astype(np.uint8)
        h1 = sampled[:, 1].astype(np.uint8)
        draws = rng.random((count, opponent.k), dtype=np.float32)
        # The legacy whole-game simulator numbers P1's opening as depth zero;
        # engine.run starts immediately after that opening. Preserve its
        # random stream so the two evaluators can be compared game by game.
        draws[:, :-1] = draws[:, 1:]
        opening = opening_choices[h0].astype(np.uint8)
        returns = engine.run(h0, h1, opening, draws,
                             responder_seat=0, p2_first_table=first_table)
        results.append(returns)
        if progress_path is not None:
            partial = np.concatenate(results)
            win = float((1 + partial.mean()) / 2)
            se = float(partial.std(ddof=1) / (2*np.sqrt(len(partial))))
            progress_path.write_text(json.dumps({
                'policy': 'FIRST_B', 'games': at+count,
                'target_games': games, 'p1_win': win,
                'p1_win_ci95': [win-1.96*se, win+1.96*se],
                'elapsed_seconds': time.perf_counter()-started,
                'p2_policy_prefetch_queries': opponent.prefetch_queries,
                'p2_policy_network_rows': opponent.prefetch_network_rows,
                'responder_choice_seconds': engine.later_choice_s},
                indent=2), encoding='utf-8')
        if at % (batch*4) == 0:
            print(json.dumps({'policy': 'FIRST_B', 'games': at+count,
                              'total': games, 'seconds': time.perf_counter()-started,
                              'p2_policy_network_rows': opponent.prefetch_network_rows}),
                  flush=True)
    values = np.concatenate(results)
    win = float((1+values.mean())/2)
    se = float(values.std(ddof=1)/(2*np.sqrt(len(values))))
    return {'p1_win': win, 'p1_win_ci95': [win-1.96*se, win+1.96*se],
            'games': games, 'elapsed_seconds': time.perf_counter()-started,
            'method': 'gpu_batched',
            'p2_policy_prefetch_queries': opponent.prefetch_queries,
            'p2_policy_network_rows': opponent.prefetch_network_rows,
            'responder_choice_seconds': engine.later_choice_s,
            'responder_unique_choices': engine.later_unique}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--blueprint', type=Path, required=True)
    ap.add_argument('--j-policy', type=Path, required=True)
    ap.add_argument('--p2-export', type=Path, required=True)
    ap.add_argument('--responder-export', type=Path,
                    help='Build the frozen P1 depth-one attacker against this P2 export')
    ap.add_argument('--run-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--policies', nargs='+', choices=('B', 'J', 'M03', 'FIRST_B'), default=['B', 'J', 'M03'])
    ap.add_argument('--games', type=int, default=8192)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--method', choices=('legacy', 'batched'), default='batched')
    ap.add_argument('--seed', type=int, default=20261026)
    args = ap.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in args.policies:
        if name == 'FIRST_B' and args.method == 'batched':
            results[name] = score_first_b_batched(
                args.blueprint, args.p2_export, args.games, args.batch,
                args.seed, args.output/'progress.json', args.responder_export)
        else:
            policy = FrozenP2(args.blueprint, args.j_policy, name,
                              args.p2_export, args.run_root)
            results[name] = score(policy, args.games, args.batch, args.seed,
                                  args.output/'progress.json')
        (args.output/'metrics.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
        print(json.dumps({'complete_policy': name, 'result': results[name]}), flush=True)


if __name__ == '__main__':
    main()
