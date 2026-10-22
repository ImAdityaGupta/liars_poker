"""Summarize the frozen v2 benchmark by stratum and third-claim family."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


FAMILIES = ('high card/pair', 'two pair', 'trips', 'full house', 'quads')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory', type=Path)
    args = ap.parse_args()
    s = np.load(args.directory/'states.npz')
    a = np.load(args.directory/'labels_0.npy')
    b = np.load(args.directory/'labels_1.npy')
    source = s['source']
    family = np.digitize(s['claims'][:, 2], [12, 27, 33, 63])
    out = {'counts': {}, 'strata': {}}
    for code, name in ((0, 'on_policy'), (1, 'p1_decision'),
                       (2, 'p2_menu'), (3, 'uniform_legal')):
        mask = source == code
        out['counts'][name] = int(mask.sum())
        out['strata'][name] = {'by_family': {}}
        for j, label in enumerate(FAMILIES):
            selected = mask & (family == j)
            if not selected.any():
                continue
            diff = a[selected].astype(np.float64)-b[selected].astype(np.float64)
            out['strata'][name]['by_family'][label] = {
                'leaves': int(selected.sum()),
                'share': float(selected.sum()/mask.sum()),
                'independent_B_rmse': float(np.sqrt(np.mean(diff[:, 0]**2))),
                'independent_J_rmse': float(np.sqrt(np.mean(diff[:, 1]**2))),
                'B_call_above_0.99': float(np.mean(s['call_probability'][selected, 0] > .99))}
    out['selected_root_reach_sum'] = float(s['selected_root_reach'].sum())
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
