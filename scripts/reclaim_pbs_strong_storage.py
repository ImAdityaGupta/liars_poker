"""Execute only the snapshot/archive cleanup approved on 12 November 2026."""
import argparse, fcntl, hashlib, json, re, shutil, time
from pathlib import Path


def main(a):
    root=Path('/root/liars_poker').resolve()
    plan_path=root/'artifacts/pbs_strong_timing_20261112/storage_audit.json'
    plan=json.loads(plan_path.read_text())
    assert Path(plan['root']).resolve()==root
    base=root/'artifacts/showdown_rank6_hybrid34_20261029'
    allowed={'3v4-hybrid','4v3-hybrid','5v3-hybrid','3v5-hybrid','5v5-hybrid'}
    targets=[];preserved=[]
    for run in plan['runs']:
        assert run['name'] in allowed
        folder=base/run['name']/'snapshots'
        for name in run['keep']:
            p=folder/name;assert p.is_dir() and not p.is_symlink(),p
            preserved.extend(p.rglob('*'))
        for entry in run['checkpoints']:
            p=root/entry['path'];assert p.is_file(),p;preserved.append(p)
        for name in run['candidate_paths']:
            assert re.fullmatch(r'\d{8}i',name) and name not in run['keep']
            p=folder/name
            assert p.resolve().parent==folder.resolve() and not p.is_symlink(),p
            targets.append(p)
    archive=root/'archive_receipts/hybrid152k_20261110.tar.zst'
    expected='9dba8baa57834e2444c10537d95ee9d8498dac76d8351eb7cd5572bcc27e6357'
    if archive.exists():
        with archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected
    preserved={str(p):p.stat().st_size for p in preserved if p.is_file()}
    receipt=root/'artifacts/pbs_strong_timing_20261112/approved_cleanup.json'
    report=dict(approved='User: reclaim the things you have identified, 12 November 2026',
        targets=[str(p) for p in targets],archive=str(archive),archive_sha256=expected,
        preserved=preserved,free_before_gib=shutil.disk_usage(root).free/2**30,completed=False)
    receipt.write_text(json.dumps(report,indent=2))
    if not a.execute:
        print(json.dumps(dict(snapshot_directories=len(targets),free_gib=report['free_before_gib'])));return
    with (root/'artifacts/pbs_dual_gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for p in targets:
            if p.exists():shutil.rmtree(p)
        if archive.exists():archive.unlink()
        for name,size in preserved.items():
            p=Path(name);assert p.is_file() and p.stat().st_size==size,p
    report.update(completed=True,free_after_gib=shutil.disk_usage(root).free/2**30,utc=time.time())
    receipt.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ('preserved','targets')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');main(p.parse_args())
