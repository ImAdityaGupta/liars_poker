"""Index saved terminal prefixes once; the monitor adds later JSON records.

CPU-only. Does not modify the scorer, its records, or its statistical sample.
Run after opening prefix generation has finished.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import torch


def snapshot(folder):
    torch.set_num_threads(1)
    result = dict(utc=datetime.now(timezone.utc).isoformat(), seats={})
    for seat in (0, 1):
        saved, finished = [], []
        for path in sorted((folder / 'states').glob(f'p{seat + 1}_*.pt')):
            state = torch.load(path, map_location='cpu', weights_only=False)
            index = int(path.stem.split('_')[-1])
            saved.append(index)
            if state.get('done'):
                finished.append(index)
        result['seats'][f'P{seat + 1}'] = dict(saved_indices=saved, finished_indices=finished)
    path = folder / 'saved_progress.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result), encoding='utf-8')
    tmp.replace(path)
    print(json.dumps({seat: dict(saved=len(v['saved_indices']), finished=len(v['finished_indices']))
                      for seat, v in result['seats'].items()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    snapshot(parser.parse_args().folder)
