"""Remove the four historical groups explicitly approved on 28 October."""
import json
from pathlib import Path
import shutil
import time

ROOT = Path('/root/liars_poker/artifacts').resolve()
groups = {}
protected = []
for name in ('cfr69_nested_meta_20261021', 'cfr69_r_meta_20261024'):
    targets = []
    for solve in (ROOT/name).glob('solve*'):
        snaps = sorted(p for p in solve.glob('snapshot_*') if (p/'complete.json').exists())
        if snaps:
            protected.append(snaps[-1])
        for snap in snaps[:-1]:
            if snap == ROOT/'cfr69_nested_meta_20261021/solve_m02/snapshot_01000':
                protected.append(snap)
                continue
            targets.append(snap)
    groups[name+'/intermediate_snapshots'] = targets
groups['R continuation columns'] = sorted((ROOT/'cfr69_r_meta_20261024').glob('column_*'))
groups['old guarded roots'] = [ROOT/'cfr69_guarded_first_response_v2_20261020/roots']
assert [len(v) for v in groups.values()] == [126, 21, 8, 1], 'Inventory changed; re-audit before deletion'
protected.extend([
    ROOT/'cfr69_opening_rollout_bench_20261020/base_policy',
    ROOT/'cfr69_opening_rollout_bench_20261020/j_policy',
    ROOT/'cfr69_hybrid_both_20261026/snapshots/00013500i',
])
fingerprints = {str(p): (p.stat().st_size, p.stat().st_mtime_ns)
                for folder in protected for p in folder.rglob('*') if p.is_file()}
entries = []
for group, paths in groups.items():
    for path in paths:
        assert path.is_dir() and not path.is_symlink()
        assert path.resolve() == path and path.is_relative_to(ROOT)
        assert not any(p.is_relative_to(path) for p in protected)
        assert 'cfr69_rho_meta_20261026' not in path.parts
        files = list(path.rglob('*'))
        assert not any(p.is_symlink() for p in files)
        entries.append(dict(group=group,path=str(path),
                            bytes=sum(p.stat().st_blocks*512 for p in files if p.is_file())))
assert 32*2**30 < sum(e['bytes'] for e in entries) < 33*2**30
out = ROOT/'cfr69_completed_archive_20261027/approved_old_mr_cleanup_20261028.json'
report = dict(started=time.time(), free_before=shutil.disk_usage(ROOT).free,
              planned=entries, removed=[], protected=[str(p) for p in protected])
out.write_text(json.dumps(report,indent=2))
for entry in entries:
    shutil.rmtree(entry['path'])
    report['removed'].append(entry)
    out.write_text(json.dumps(report,indent=2))
for name, before in fingerprints.items():
    p=Path(name)
    assert p.is_file() and (p.stat().st_size,p.stat().st_mtime_ns)==before
report.update(finished=time.time(),free_after=shutil.disk_usage(ROOT).free,
              removed_bytes=sum(e['bytes'] for e in report['removed']),protected_verified=True)
out.write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ('planned','removed','protected')}))
