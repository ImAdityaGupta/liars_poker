"""Resolve a menu responder to the policy snapshot recorded by its leaf column."""
from __future__ import annotations

import json
from pathlib import Path


def responder_snapshot(run_root: Path, index: int) -> Path:
    metrics_path = run_root/f'leaf_table_r{index}_full_16'/'metrics.json'
    metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
    snapshot = Path(metrics['snapshot'])
    if not snapshot.is_absolute():
        snapshot = Path(__file__).resolve().parents[1]/snapshot
    if not (snapshot/'opening.npy').exists() or not (snapshot/'response.npy').exists():
        raise FileNotFoundError(f'{metrics_path} names incomplete R{index} source {snapshot}')
    return snapshot
