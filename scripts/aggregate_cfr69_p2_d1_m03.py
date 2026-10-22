"""Pool independent M03 P2 fresh-P1-D1 evaluation shards."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()

    shards = []
    for path in args.inputs:
        data = json.loads(path.read_text(encoding='utf-8'))
        row = data.get('M03', data)
        if row.get('policy', 'M03') != 'M03':
            raise ValueError(f'{path} is not an M03 shard')
        n = int(row['games'])
        if n < 2:
            raise ValueError(f'{path} has fewer than two games')
        mean = float(row['p1_win'])
        halfwidth = (float(row['p1_win_ci95'][1]) -
                     float(row['p1_win_ci95'][0])) / 2
        sample_variance = n * (halfwidth / 1.96) ** 2
        shards.append((str(path), n, mean, sample_variance))

    total = sum(n for _, n, _, _ in shards)
    mean = sum(n * m for _, n, m, _ in shards) / total
    sse = sum((n - 1) * variance + n * (m - mean) ** 2
              for _, n, m, variance in shards)
    se = math.sqrt(sse / (total - 1) / total)
    result = {
        'policy': 'M03', 'games': total, 'p1_win': mean,
        'p1_win_ci95': [mean - 1.96 * se, mean + 1.96 * se],
        'shards': [{'path': path, 'games': n, 'p1_win': m}
                   for path, n, m, _ in shards],
    }
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
