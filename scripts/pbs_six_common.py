"""Isolated, durable records for the uniform-six engineering study."""
from pathlib import Path
import hashlib
import json
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/pbs_uniform_six_20261129'


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, allow_nan=False), encoding='utf8')
    temp.replace(path)


def event(**value):
    value = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **value)
    atomic(OUT / 'status.json', value)
    with (OUT / 'events.jsonl').open('a', encoding='utf8') as f:
        f.write(json.dumps(value, allow_nan=False) + '\n')
    print(json.dumps(value, allow_nan=False), flush=True)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()
