"""Read-only CPU audit of the current-half learner's saved supervision."""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    state = torch.load(args.run / 'checkpoint.pt', map_location='cpu', weights_only=False)
    data = state['replay']['data']
    histories = [int(lo) | (int(hi) << 62) for lo, hi in
                 zip(data['history_lo'].tolist(), data['history_hi'].tolist())]
    report = {'round': state['active']['round'], 'rows': len(histories),
              'hands_per_head': data['v0'].shape[-1], 'sources': {}}
    for source, name in ((0, 'ordinary_search_roots'), (1, 'extra_query_teachers')):
        ids = (data['source'] == source).nonzero().flatten().tolist()
        report['sources'][name] = {
            'rows': len(ids),
            'training_rows': sum(not bool(data['validation'][i]) for i in ids),
            'unique_public_histories': len({histories[i] for i in ids}),
            'by_ply': dict(sorted(Counter(histories[i].bit_count() for i in ids).items())),
            'by_round': dict(sorted(Counter(int(data['birth'][i]) for i in ids).items())),
            'by_actor': dict(sorted(Counter(int(data['actor'][i]) for i in ids).items())),
        }
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
