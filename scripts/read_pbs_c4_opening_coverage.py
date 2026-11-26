"""CPU-only audit of saved C4 trajectories; no policy queries or GPU work."""
import json
from collections import Counter
from pathlib import Path

import torch


def main():
    torch.set_num_threads(1)
    root = Path('/root/liars_poker/artifacts/pbs_sog_learning_lab_20261121/five_search_20261124')
    meta = torch.load(root/'openings/opening4ply_plus1m/metadata.pt', map_location='cpu', weights_only=False)
    index, degrees = meta['index'], meta['degrees']
    output = {'definition': 'A real decision is outside the opening when its saved node has no action rows. Counts are sampled public trajectories with private hands integrated.'}
    for name in ('c4_uniform4_plus1m', 'c4_vs_hybrid152'):
        result = {}
        for seat in (0, 1):
            records = [json.loads(p.read_text()) for p in sorted((root/name/'records').glob(f'p{seat+1}_*.json'))]
            own_exits, tree_exits, first_own = 0, 0, Counter()
            seconds = 0.
            for row in records:
                history = 0
                own, any_exit = False, False
                for ply, action in enumerate(row['actions']):
                    node = index.get(history)
                    outside = node is None or int(degrees[node]) == 0
                    any_exit |= outside
                    if ply % 2 == seat and outside and not own:
                        own = True
                        first_own[ply+1] += 1
                    if action == 0:
                        break
                    history |= 1 << (action-1)
                own_exits += own
                tree_exits += any_exit
                seconds += row.get('seconds', 0.)
            n = len(records)
            result[f'P{seat+1}'] = dict(trajectories=n, needs_later_defender_policy=own_exits,
                needs_later_defender_policy_percent=100*own_exits/n if n else None,
                any_decision_outside_opening=tree_exits,
                any_decision_outside_opening_percent=100*tree_exits/n if n else None,
                first_later_defender_decision=dict(first_own), recorded_scoring_seconds=seconds)
        output[name] = result
    output['optimized_attacker'] = {}
    for panel in ('C4_p1', 'C4_p2'):
        folder = root/'continuation_attack'/panel
        freeze = json.loads((folder/'freeze.json').read_text())
        score = json.loads((folder/'result.json').read_text())
        output['optimized_attacker'][panel] = dict(
            freeze={k: freeze[k] for k in ('frontier_probability', 'reached_frontiers', 'construction_seconds', 'utc')},
            scoring={k: score.get(k) for k in ('score', 'seconds', 'new_solves', 'utc')})
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
