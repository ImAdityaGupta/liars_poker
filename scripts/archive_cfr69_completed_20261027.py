"""Curated completed-experiment archives; never includes active rho or mu runs."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import time
import zstandard as zstd

ROOT = Path('/root/liars_poker')
ART = ROOT / 'artifacts'
OUT = ART / 'cfr69_completed_archive_20261027'
CHUNK = 1024**2

def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2))
    os.replace(temp, path)

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(CHUNK), b''):
            h.update(data)
    return h.hexdigest()

def selection():
    bundles = {name: set() for name in ('policies', 'records_code_research', 'resume_values', 'hybrid_resume')}
    def add(group, path):
        if path.is_file() and not path.is_symlink():
            bundles[group].add(path.relative_to(ROOT).as_posix())
    def tree(group, path):
        for p in path.rglob('*'):
            add(group, p)
    for run, pattern in [('cfr69_nested_meta_20261021', 'solve*'),
                         ('cfr69_p2_nested_meta_20261023', 'solve_q*'),
                         ('cfr69_r_meta_20261024', 'solve_r*')]:
        for solve in (ART / run).glob(pattern):
            snapshots = sorted(p for p in solve.glob('snapshot_*') if (p/'complete.json').exists())
            if snapshots:
                tree('policies', snapshots[-1])
    for folder in (ART/'cfr69_meta_20261020').glob('iteration_*'):
        add('policies', folder/'opening_policy.npy')
    tree('policies', ART/'cfr69_hybrid_both_20261026/snapshots/00013500i')
    for name in ('base_policy', 'j_policy'):
        tree('policies', ART/'cfr69_opening_rollout_bench_20261020'/name)
    for arm in ('D', 'D10', 'D24', 'D2M'):
        snapshots = sorted((ART/'cfr69_plateau_forks_20261016'/arm/'snapshots').glob('*'))
        snapshots = [p for p in snapshots if (p/'average_policy').is_dir()]
        if snapshots:
            tree('policies', snapshots[-1]/'average_policy')
            add('policies', snapshots[-1]/'READY.json')
    for p in (ART/'cfr69_frozen_value_benchmark_v2_20261022').rglob('*'):
        add('records_code_research', p)
    for run in ('cfr69_frozen_value_benchmark_v1_20261022', 'cfr69_start_depth3_pilot_20261021',
                'cfr69_nested_value_pilot_20261021'):
        for p in (ART/run).rglob('*'):
            if p.is_file() and p.suffix in ('.pt', '.npz') and p.stat().st_size < 20*CHUNK:
                add('records_code_research', p)
    for run in sorted(ART.glob('cfr69_*')):
        if not run.is_dir() or any(t in run.name for t in ('rho_', 'mu_', 'completed_archive')):
            continue
        for directory, dirs, files in os.walk(run):
            keep = []
            for name in dirs:
                if (name in ('roots', 'root_cache', '__pycache__', 'snapshots')
                    or name.startswith(('snapshot_', 'table_', 'column_', 'leaf_table'))):
                    if name.startswith(('column_', 'leaf_table', 'table_')):
                        for meta in ('header.json', 'complete.json', 'progress.json', 'metadata.json', 'config.json'):
                            add('records_code_research', Path(directory)/name/meta)
                else:
                    keep.append(name)
            dirs[:] = keep
            for filename in files:
                p = Path(directory)/filename
                if p.suffix in ('.json', '.jsonl', '.log', '.md', '.csv', '.txt'):
                    add('records_code_research', p)
                elif 'eval' in str(p.relative_to(run)) and p.suffix in ('.npz', '.npy') and p.stat().st_size < 32*CHUNK:
                    add('records_code_research', p)
    for folder in ('liars_poker', 'scripts', 'tests', 'configs', 'docs'):
        for directory, dirs, files in os.walk(ROOT/folder):
            dirs[:] = [x for x in dirs if x not in ('__pycache__', '.git', 'node_modules')]
            for filename in files:
                p = Path(directory)/filename
                if p.suffix in ('.py', '.cpp', '.c', '.h', '.sh', '.ps1', '.json', '.md', '.txt', '.yaml', '.toml'):
                    add('records_code_research', p)
    for name in ('pyproject.toml', 'requirements.txt', 'REMOTE_EXPERIMENTS.md'):
        add('records_code_research', ROOT/name)
    manifest = json.loads((ART/'cfr69_archival_20261027/manifest.json').read_text())
    for entry in manifest['files']:
        add('resume_values', ART/entry['archive'])
    tree('resume_values', ART/'cfr69_archival_20261027')
    add('hybrid_resume', ART/'cfr69_hybrid_both_20261026/latest_checkpoint.pt.zst')
    return {k: sorted(v) for k, v in bundles.items()}

class HashReader:
    def __init__(self, stream):
        self.stream, self.h = stream, hashlib.sha256()
    def read(self, n):
        data = self.stream.read(n)
        self.h.update(data)
        return data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--skip-manifest', type=Path)
    parser.add_argument('--source-supplement', action='store_true')
    parser.add_argument('--omit-q-resume', action='store_true',
                        help='Build a new restart bundle without superseded Q values/checkpoints')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if not args.build:
        groups = selection()
        plan = {'groups': {k: [dict(path=p, bytes=(ROOT/p).stat().st_size) for p in paths] for k, paths in groups.items()},
                'created': time.time(), 'excluded': 'Active rho/mu, bulk R columns, intermediate snapshots, redundant old trainer states'}
        save(OUT/'plan.json', plan)
        print(json.dumps({k: dict(files=len(v), raw_bytes=sum(x['bytes'] for x in v)) for k, v in plan['groups'].items()}))
        return
    plan = json.loads((OUT/'plan.json').read_text())
    if args.omit_q_resume and 'resume_values' in plan['groups']:
        entries = plan['groups'].pop('resume_values')
        plan['groups']['resume_values_no_q'] = [x for x in entries
            if 'cfr69_p2_nested_meta_20261023' not in x['path']]
        plan['excluded'] += '; Q continuation values and Q restart checkpoint'
        save(OUT/'plan.json', plan)
    if args.source_supplement:
        plan['groups']['source_code'] = [x for x in plan['groups']['records_code_research']
                                         if not x['path'].startswith('artifacts/')]
        save(OUT/'plan.json', plan)
    skips = json.loads(args.skip_manifest.read_text()) if args.skip_manifest else {}
    index = json.loads((OUT/'index.json').read_text()) if (OUT/'index.json').exists() else {
        'created': time.time(), 'existing_local': []}
    index['bundles'] = []
    for group, entries in plan['groups'].items():
        archive = OUT/(group+'.tar.zst')
        meta_path = OUT/(group+'.json')
        if archive.exists():
            if not meta_path.exists():
                raise RuntimeError('Unverified pre-existing archive')
            index['bundles'].append(json.loads(meta_path.read_text()))
            continue
        save(OUT/'progress.json', dict(status='packing', group=group, updated=time.time()))
        members = []
        temp = archive.with_suffix('.partial')
        with temp.open('xb') as output:
            with zstd.ZstdCompressor(level=3, threads=1, write_checksum=True).stream_writer(output, closefd=False) as encoded:
                with tarfile.open(fileobj=encoded, mode='w|') as tar:
                    for i, entry in enumerate(entries):
                        p = ROOT/entry['path']
                        if entry['path'].startswith(('artifacts/cfr69_rho_', 'artifacts/cfr69_mu_')):
                            raise RuntimeError(f'Active run selected: {p}')
                        if group != 'source_code' and entry['path'] in skips and p.stat().st_size == skips[entry['path']]['bytes'] and digest(p) == skips[entry['path']]['sha256']:
                            index['existing_local'].append(dict(path=entry['path'], **skips[entry['path']]))
                            continue
                        info = tar.gettarinfo(str(p), arcname=entry['path'])
                        with p.open('rb') as source:
                            reader = HashReader(source)
                            tar.addfile(info, reader)
                        members.append(dict(path=entry['path'], bytes=info.size, sha256=reader.h.hexdigest()))
                        if i % 100 == 0:
                            save(OUT/'progress.json', dict(status='packing', group=group, completed=i, total=len(entries), updated=time.time()))
        save(OUT/'progress.json', dict(status='verifying', group=group, updated=time.time()))
        expected = {x['path']: x for x in members}
        count = 0
        with temp.open('rb') as source, zstd.ZstdDecompressor().stream_reader(source) as decoded:
            with tarfile.open(fileobj=decoded, mode='r|') as tar:
                for info in tar:
                    h = hashlib.sha256()
                    member = tar.extractfile(info)
                    for data in iter(lambda: member.read(CHUNK), b''):
                        h.update(data)
                    if (info.size, h.hexdigest()) != (expected[info.name]['bytes'], expected[info.name]['sha256']):
                        raise RuntimeError(f'Archive verification failed: {info.name}')
                    count += 1
        assert count == len(members)
        os.replace(temp, archive)
        meta = dict(group=group, archive=str(archive), bytes=archive.stat().st_size,
                    sha256=digest(archive), members=members, verified=True)
        save(meta_path, meta)
        index['bundles'].append(meta)
        save(OUT/'index.json', index)
        print(json.dumps({k: v for k, v in meta.items() if k != 'members'}), flush=True)
    save(OUT/'index.json', index)
    save(OUT/'progress.json', dict(status='complete', bytes=sum(x['bytes'] for x in index['bundles']),
                                 bundles=len(index['bundles']), updated=time.time()))

if __name__ == '__main__':
    main()
