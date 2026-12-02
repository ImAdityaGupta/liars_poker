"""Reconcile historical migration metadata with local files; never load models.

Migration entries establish what was moved to the research VM on 17 November,
not that a file still exists there. Current remote listings remain necessary.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/six_retirement_plan_20261201'


def main():
    migration = json.loads((ROOT / 'artifacts/pbs_migration_20261117/manifest.json').read_text())['files']
    groups = {}
    candidates = []
    for name, info in migration.items():
        parts = Path(name).parts
        if len(parts) < 2 or parts[0] != 'artifacts':
            continue
        row = groups.setdefault(parts[1], dict(files=0, bytes=0, local_exact_path_files=0,
                                                local_exact_path_bytes=0, model_candidates=[]))
        row['files'] += 1
        row['bytes'] += info['bytes']
        local = ROOT / name
        if local.is_file() and local.stat().st_size == info['bytes']:
            row['local_exact_path_files'] += 1
            row['local_exact_path_bytes'] += info['bytes']
        if name.endswith('.pt') and any(x in Path(name).name.lower() for x in ('model', 'round', 'a011', 'b005', 'l030', 'n006', 'snapshot')):
            record = dict(path=name, bytes=info['bytes'], local_same_path=local.exists())
            row['model_candidates'].append(record)
            candidates.append(record)
    local_matrix = []
    directory = ROOT/'artifacts/pbs_pairwise_plan_20261113/models'
    if directory.exists():
        for p in directory.glob('*.pt'):
            with p.open('rb') as f:
                sha = hashlib.file_digest(f, 'sha256').hexdigest()
            matches = [name for name, spec in migration.items() if spec.get('sha256') == sha]
            local_matrix.append(dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size,
                                     sha256=sha, migration_matches=matches))
    result = dict(note='Historical migration inventory, not a backup receipt or current remote file audit',
                  groups=groups, local_matrix_models=local_matrix)
    (OUT/'older_backup_reconciliation.json').write_text(json.dumps(result, indent=2))
    print('Local frozen matrix models:')
    print(json.dumps(local_matrix, indent=2))
    for group in ('pbs18_20261103','pbs18_20261104','pbs30_20261104','pbs55_seat_B_20261110',
                  'pbs_strong_B_20261112','pbs_dense_20261116','pbs_half_neural_20261116'):
        row=groups.get(group)
        if row:
            print(group, json.dumps({k:v for k,v in row.items() if k!='model_candidates'}))
            print(json.dumps(row['model_candidates'][-16:],indent=2))


if __name__ == '__main__':
    main()
