"""Create a small, hashed preservation manifest for playable six-rank references.

No checkpoint collection, deletion or in-memory archive. Compressed policy arrays
are copied as-is by the separate resumable download script.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / 'artifacts/pbs_sog_learning_lab_20261121'
OUT = ROOT / 'artifacts/showdown55_references_20261129'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 2**20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for folder in [LAB/'matrix_refit_20261125/refit/opening_4096',
                   LAB/'continuation_games_20261126/final/opening']:
        record = json.loads((folder/'complete.json').read_text())
        paths += [folder/'complete.json', folder/'metadata.pt']
        paths += [folder/f'{key}.zst' for key in record['arrays']]
        assert digest(folder/'metadata.pt') == record['metadata_sha256']
    paths += [LAB/'matrix_refit_20261125/refitted_M.pt',
              LAB/'matrix_fit_review_20261122/projected_payoff.pt',
              LAB/'continuation_games_20261126/fit512/game/model.pt',
              LAB/'continuation_games_20261126/final/selection.json']
    # Small provenance and scores, including all completed historical comparisons.
    score_paths = []
    for folder in [LAB/'continuation_games_20261126/final', LAB/'matrix_refit_20261125',
                   LAB/'gadget_regularization_20261125', LAB/'frozen_matrix_20261126']:
        score_paths += [p for p in folder.rglob('*.json')
                       if p.stat().st_size < 4*2**20 and not any('cache' in z for z in p.parts)]
    scores = OUT/'scores_and_provenance.tar.gz'
    with tarfile.open(scores, 'w:gz') as tar:
        for p in sorted(set(score_paths)):
            tar.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
    paths.append(scores)
    code = OUT/'source.tar.gz'
    if not code.exists():
        with tarfile.open(code, 'w:gz') as tar:
            for folder in ('scripts', 'liars_poker'):
                for p in sorted((ROOT/folder).rglob('*.py')):
                    tar.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
            for name in ('requirements.txt', 'pyproject.toml'):
                if (ROOT/name).exists(): tar.add(ROOT/name, arcname=name)
    paths.append(code)
    rows = []
    for p in sorted(set(paths)):
        assert p.is_file(), p
        rows.append(dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=digest(p)))
    result = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  purpose='Playable G50/G0/G100 and 2x2_50; source, matrices, scores; no resumable CFR/replay state',
                  policies={'G50': 'refitted single M; alpha .5', 'G0': 'same opening/M; alpha 0',
                            'G100': 'same opening/M; alpha 1', '2x2_50': 'final 8192 opening; 2x2 game; alpha .5'},
                  files=rows, bytes=sum(r['bytes'] for r in rows), free_gib=shutil.disk_usage(ROOT).free/2**30)
    (OUT/'manifest.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k != 'files'}))


if __name__ == '__main__': main()
