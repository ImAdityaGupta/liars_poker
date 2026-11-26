"""Count saved opening frontiers from topology only; no search or GPU work."""
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path


def prepare(folder):
    import torch
    folder = Path(folder)
    receipt = json.loads((folder / 'complete.json').read_text())
    metadata = folder / 'metadata.pt'
    digest = hashlib.sha256(metadata.read_bytes()).hexdigest()
    assert digest == receipt['metadata_sha256']
    data = torch.load(metadata, map_location='cpu', weights_only=False)
    degrees = data['degrees'].tolist()
    expanded = [str(h) for h, n in data['index'].items() if degrees[n] > 0]
    destination = folder / 'dashboard_coverage.json.gz'
    temporary = destination.with_suffix('.tmp')
    with gzip.open(temporary, 'wt', encoding='utf8') as f:
        json.dump(dict(k=data['k'], metadata_sha256=digest, expanded=expanded), f)
    temporary.replace(destination)
    return dict(path=str(destination), expanded=len(expanded), bytes=destination.stat().st_size)


@lru_cache(maxsize=8)
def coverage(path):
    with gzip.open(path, 'rt', encoding='utf8') as f:
        data = json.load(f)
    return data['k'], frozenset(map(int, data['expanded']))


def is_tail(actions, seat, prefix, k, expanded):
    """Same coverage boundary as ExactOpening.safe(), including D1 probes."""
    history = 0
    for action in actions:
        actor, length = history.bit_count() % 2, history.bit_length()
        if length != k:
            if actor == seat:
                safe = history in expanded
            elif history.bit_count() // 2 < prefix:
                safe = True
            else:
                safe = all(a == k - 1 or history | (1 << a) in expanded
                           for a in range(length, k))
            if not safe:
                return True
        if not action:
            return False
        history |= 1 << (action - 1)
    raise ValueError('Saved public trajectory did not terminate')


@lru_cache(maxsize=128)
def counts(folder, opening, seat, prefix, n):
    k, expanded = coverage(str(Path(opening) / 'dashboard_coverage.json.gz'))
    records = sorted((Path(folder) / 'records').glob(f'p{seat+1}_*.json'))[:n]
    assert len(records) == n
    tail = played = 0
    for i, path in enumerate(records):
        r = json.loads(path.read_text())
        assert r['index'] == i
        tail += is_tail(r['actions'], seat, prefix, k, expanded)
        played += bool(r['outside_opening'])
    return dict(n=n, tail_n=tail, played_tail_n=played)


def attach(panel, folder, opening):
    panel = dict(panel)
    panel['tail_counts'] = {}
    for seat, name in enumerate(('P1', 'P2')):
        score = panel['scores'].get(name)
        if score:
            value = counts(str(folder), str(opening), seat, panel['prefix'], score['n'])
            if 'tail_n' in score:
                assert value['tail_n'] == score['tail_n'], 'Topology/replay tail count mismatch'
            panel['tail_counts'][name] = value
    return panel


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('openings', nargs='+')
    for opening in p.parse_args().openings:
        print(json.dumps(prepare(opening)))
