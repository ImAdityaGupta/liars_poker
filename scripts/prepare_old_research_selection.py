"""Prepare non-destructive retention manifest from local catalogs and remote ls.

No networking, tensor loading, deletion, or extraction. Historical source hashes
are explicitly distinguished from fresh remote hashes.
"""
import collections
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/six_retirement_plan_20261201'
LAB = 'artifacts/pbs_sog_learning_lab_20261121/'


def parse_listing(path, folder=None):
    rows = {}
    for line in path.read_text().splitlines():
        if line.endswith(':') and '/root/liars_poker/' in line:
            folder = line.split('/root/liars_poker/', 1)[1][:-1]
        elif folder and line.startswith('-'):
            parts = line.split(None, 8)
            if len(parts) == 9:
                rows[folder+'/'+parts[8]] = dict(bytes=int(parts[4]), inventory=str(path.relative_to(ROOT)))
    return rows


def main():
    migration = json.loads((ROOT/'artifacts/pbs_migration_20261117/manifest.json').read_text())['files']
    remote = {}
    for path in (OUT/'61054688').glob('*files_20261202.txt'):
        remote.update(parse_listing(path))
    remote.update(parse_listing(OUT/'61054688/continuation_root_files_20261202.txt', LAB+'continuation_games_20261126'))
    remote.update(parse_listing(OUT/'61054688/lab.txt', LAB.rstrip('/')))
    local = collections.defaultdict(list)
    manifests = [ROOT/'artifacts/gpu_A_backup_20261129/manifest.json',
                 ROOT/'artifacts/showdown55_references_20261129/manifest.json']
    manifests += list((OUT/'archive_catalogs').glob('*.json'))
    for path in manifests:
        doc = json.loads(path.read_text())
        files = doc['files']
        if isinstance(files, dict):
            files = [dict(path=name, **info) for name, info in files.items()]
        for row in files:
            if row.get('link'): continue
            name = row['path'].removeprefix('./')
            if '/root/liars_poker/' in name:
                name = name.split('/root/liars_poker/',1)[1]
            local[name].append(dict(catalog=str(path.relative_to(ROOT)), **row))
    # Exact local loose model copies, checked by hash against historical manifest.
    for path in (ROOT/'artifacts/pbs_pairwise_plan_20261113/models').glob('*.pt'):
        with path.open('rb') as f: digest = hashlib.file_digest(f,'sha256').hexdigest()
        for name, spec in migration.items():
            if spec.get('sha256') == digest:
                local[name].append(dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size, sha256=digest,
                                        catalog='Fresh local hash matched historical source manifest'))
    web = ROOT/'artifacts/showdown_web_20261030/src'
    web_rows = []
    if web.exists():
        for path in web.rglob('*'):
            if not path.is_file(): continue
            name = path.relative_to(web).as_posix()
            if name not in migration: continue
            spec = migration[name]
            if path.stat().st_size != spec['bytes']: continue
            with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
            if digest == spec.get('sha256'):
                item=dict(path=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,sha256=digest,
                          catalog='Fresh web-source hash matched historical source manifest')
                local[name].append(item)
                web_rows.append(dict(source=name,**item))
    (OUT/'web_source_matches_20261202.json').write_text(json.dumps(web_rows,indent=2))
    (OUT/'local_catalog_index.json').write_text(json.dumps(local, indent=2))
    (OUT/'61054688/current_selected_inventory.json').write_text(json.dumps(remote,indent=2))
    print('Web source matches',len(web_rows),sum(r['bytes'] for r in web_rows))
    print('\nCURRENT INVENTORY', len(remote),sum(r['bytes'] for r in remote.values()))
    print('\nLOCAL POLICY MEMBERS')
    for name, entries in local.items():
        if '/average_policy/' in name and name.endswith('metadata.json'):
            print(name,entries[0]['catalog'])


if __name__ == '__main__': main()
