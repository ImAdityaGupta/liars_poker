"""Save an exact opening marginal from an already scheduled streaming solve.

Only a 246 x 69 first-action table is retained. An extra observer index requests
the final average without adding an update, drawing randomness or playing a game.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch


def observe_opening(search, sink):
    original = search.stream_opening

    def stream(draws, updates, callback, values=False, log=None):
        sentinel = len(draws)
        count = search.budget(-1, updates)
        requested = torch.cat((draws, draws.new_tensor([count])))

        def consume(ids, policy, belief):
            if bool((ids == sentinel).any()):
                tree = search.tree(-1, 0)
                edges = tree.levels[0]['edges']
                try:
                    sink(belief[0, edges].T.detach().cpu().numpy().copy(), count)
                except OSError as error:
                    if log is not None:
                        log(kind='opening_behaviour_io_error', error=str(error))
            actual = ids[ids < sentinel]
            if len(actual):
                callback(actual, policy, belief)

        return original(requested, updates, consume, values=values, log=log)

    search.stream_opening = stream
    return search


def recorder(search, out, model_round, phase, arm):
    from scripts.pbs55_runtime import SPEC
    from liars_poker.env import rules_for_spec
    rules = rules_for_spec(SPEC)
    kinds = ('RankHigh', 'Pair', 'TwoPair', 'Trips', 'FullHouse', 'Quads')
    groups = np.array([kinds.index(kind) for kind, _ in rules.claims])
    path = Path(out) / 'opening_behaviour'
    path.mkdir(parents=True, exist_ok=True)

    def save(policy, updates):
        if policy.shape != (len(search.d), search.t.shape[-1]):
            raise ValueError('Unexpected opening table shape')
        if not np.isfinite(policy).all() or (policy < 0).any():
            raise ValueError('Invalid opening policy')
        np.testing.assert_allclose(policy.sum(1), 1, atol=3e-5)
        weights = search.d.double().sum(1).cpu().numpy()
        weights /= weights.sum()
        marginal = weights @ policy
        entropy = -(policy * np.log2(np.maximum(policy, 1e-30))).sum(1)
        stem = f'r{model_round:04d}_{phase}'
        table = path / (stem + '.npz')
        temporary_table = table.with_suffix('.tmp')
        with temporary_table.open('wb') as stream:
            np.savez_compressed(stream, policy=policy, hand_weights=weights)
        temporary_table.replace(table)
        result = dict(arm=arm, model_round=model_round, phase=phase, updates=updates,
                      utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                      category_percent={kind: float(marginal[groups == i].sum() * 100)
                                        for i, kind in enumerate(kinds)},
                      claim_percent=(marginal * 100).tolist(),
                      conditional_entropy_bits=float(weights @ entropy),
                      mean_claim=float(marginal @ np.arange(1, len(marginal) + 1)),
                      table=str(path / (stem + '.npz')),
                      method='Exact deal-weighted linear mixture of pre-update opening policies; no sampled games')
        target = path / (stem + '.json')
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2))
        temporary.replace(target)
        return result

    return observe_opening(search, save)
