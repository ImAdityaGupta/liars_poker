"""Compare frozen O4 early probabilities and exact self-play reaches; CPU only."""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import itertools
import json
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from liars_poker.serialization import load_policy
from liars_poker.core import possible_starting_hands
from liars_poker.infoset import InfoSet, CALL, EXACT
from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    scores = [json.loads(x) for x in (a.root/'evaluations.jsonl').read_text().splitlines()]
    scores = [x for x in scores if x['policy_kind'] == 'o4' and x['measured_training_min'] >= 14]
    result = {'snapshots': []}
    for ev in scores:
        p, spec = load_policy(ev['policy_dir'])
        assert spec.allow_exact
        hands = possible_starting_hands(spec)
        k = len(p.rules.claims)
        histories = [()] + [(c,) for c in range(k)] + list(itertools.combinations(range(k), 2))
        index = {h: i for i, h in enumerate(histories)}
        features = np.concatenate([p.encoder.encode_hands(hands, h) for h in histories])
        legal = np.zeros((len(histories), p.rules.action_count), dtype=bool)
        for i, h in enumerate(histories):
            if h:
                legal[i, 0] = legal[i, -1] = True
            legal[i, (h[-1]+2 if h else 1):k+1] = True
        probs = np.zeros((len(histories), len(hands), p.rules.action_count))
        with torch.inference_mode():
            x = torch.from_numpy(features)
            for seat in (0, 1):
                logits = p._model(seat)(x).reshape(probs.shape)
                vals = logits.masked_fill(~torch.from_numpy(legal[:, None, :]), -torch.inf).softmax(-1).numpy()
                rows = [i for i, h in enumerate(histories) if len(h) % 2 == seat]
                probs[rows] = vals[rows]
        for i in (0, 4, len(histories)-1):
            h = histories[i]
            check = p.action_probs(InfoSet(len(h) % 2, hands[0], h))
            assert all(abs(probs[i, 0, p.rules.action_column(c)]-v) < 1e-6 for c, v in check.items())
        joint = np.array([[adjustment_factor(spec, (), x)*adjustment_factor(spec, x, y)
                           for y in hands] for x in hands], dtype=float)
        joint /= joint.sum()
        reach = np.zeros((len(histories), len(hands)))
        for i, h in enumerate(histories):
            weights = joint.copy()
            for depth, c in enumerate(h):
                row = probs[index[h[:depth]], :, c+1]
                weights *= row[:, None] if depth % 2 == 0 else row[None, :]
            reach[i] = weights.sum(axis=1 if len(h) % 2 == 0 else 0)
        result['snapshots'].append(dict(snapshot=ev['snapshot'], iteration=ev['iteration'],
            exploitability=ev['exploitability'], policy=ev['policy_dir'],
            probabilities=probs.tolist(), reach=reach.tolist()))
    result.update(hands=hands, histories=histories,
        actions=['CALL'] + [f'{c} {v}' for c, v in p.rules.claims] + ['EXACT'])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, separators=(',', ':')))
    print(json.dumps({'snapshots': [x['snapshot'] for x in result['snapshots']],
                      'histories': len(histories), 'hands': len(hands), 'output': str(a.output)}))


if __name__ == '__main__':
    main()
