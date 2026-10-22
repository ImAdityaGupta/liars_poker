"""Export the P2 average strategy already learned by a nested CFR+ solve."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout
from scripts.run_cfr69_nested_table_first import fallback_policy_rows


def hash_file(path: Path) -> str:
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def normalize(rows: np.ndarray, fallback: np.ndarray) -> tuple[np.ndarray, int]:
    mass = rows.sum(axis=-1, keepdims=True)
    visited = mass[..., 0] > 0
    out = np.broadcast_to(fallback, rows.shape).copy()
    out[visited] = rows[visited] / mass[visited]
    return out.astype(np.float32), int(np.count_nonzero(visited))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--blueprint', type=Path, required=True)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--meta-iteration', type=int, required=True)
    args = ap.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite {args.output}')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    arrays = checkpoint['arrays']
    engine = BatchedOpeningRollout(str(args.blueprint), 'cuda')
    k, n = engine.n_claims, len(engine.hands)
    first_average = arrays['p2_first_average'].numpy().reshape(k, n, k+1)
    first_fallback = fallback_policy_rows(engine, 1,
                                         np.arange(k, dtype=np.uint8)[:, None]).cpu().numpy()
    first, first_visited = normalize(first_average, first_fallback)
    options = ['B', 'J', *[f'R{i}' for i in range(1, args.meta_iteration)], 'Call']
    menu_average = arrays['menu_average'].numpy()
    if menu_average.shape != (52394*n, len(options)):
        raise ValueError(f'Unexpected menu shape {menu_average.shape}, options {options}')
    menu, menu_visited = normalize(menu_average.reshape(52394, n, len(options)),
                                   np.eye(1, len(options), 0, dtype=np.float32)[0])
    assert np.allclose(first.sum(-1), 1, atol=1e-5)
    assert np.allclose(menu.sum(-1), 1, atol=1e-5)
    np.save(args.output/'p2_first.npy', first)
    np.save(args.output/'p2_menu.npy', menu)
    info = {'meta_iteration': args.meta_iteration,
            'cfr_iteration': int(checkpoint['iteration']),
            'options': options, 'p2_first_visited_rows': first_visited,
            'p2_first_total_rows': k*n,
            'p2_menu_visited_rows': menu_visited,
            'p2_menu_total_rows': 52394*n,
            'fallback_first': 'B', 'fallback_menu': 'B',
            'checkpoint_sha256': hash_file(args.checkpoint)}
    (args.output/'manifest.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
