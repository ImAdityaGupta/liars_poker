"""Delete only the three backup groups explicitly approved on 28 October."""
import hashlib
import json
from pathlib import Path
import shutil
import time

ROOT = Path('/root/liars_poker')
archive = ROOT / 'artifacts/cfr69_completed_archive_20261027'
proof = json.loads((archive / 'laptop_verified_20261028.json').read_text())
index = json.loads((archive / 'index.json').read_text())
targets = {}
for bundle in index['bundles']:
    name = Path(bundle['archive']).name
    assert proof[name]['sha256'] == bundle['sha256']
    assert proof[name]['bytes'] == bundle['bytes']
    targets[archive / name] = (bundle['bytes'], bundle['sha256'])
    if bundle['group'] in ('resume_values_no_q', 'hybrid_resume'):
        for entry in bundle['members']:
            path = ROOT / entry['path']
            if path.suffix == '.zst' and path.parts[4] in (
                    'cfr69_nested_meta_20261021', 'cfr69_r_meta_20261024',
                    'cfr69_hybrid_both_20261026'):
                targets[path] = (entry['bytes'], entry['sha256'])
old = json.loads((archive / 'resume_values.json').read_text())
targets[archive / 'resume_values.tar.zst'] = (old['bytes'], old['sha256'])
assert 14 * 2**30 < sum(size for size, digest in targets.values()) < 16 * 2**30
for path, (size, digest) in targets.items():
    assert path.resolve().is_relative_to(ROOT / 'artifacts') and not path.is_symlink()
    assert path.stat().st_size == size, str(path)
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    assert h.hexdigest() == digest, str(path)
    print('verified', path.relative_to(ROOT), flush=True)
report = dict(started=time.time(), free_before=shutil.disk_usage(ROOT).free, removed=[])
report_path = archive / 'approved_cleanup_20261028.json'
for path, (size, digest) in targets.items():
    path.unlink()
    report['removed'].append(dict(path=str(path.relative_to(ROOT)), bytes=size, sha256=digest))
    report_path.write_text(json.dumps(report, indent=2))
report.update(finished=time.time(), free_after=shutil.disk_usage(ROOT).free,
              removed_bytes=sum(x['bytes'] for x in report['removed']))
report_path.write_text(json.dumps(report, indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='removed'}), flush=True)
