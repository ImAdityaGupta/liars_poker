"""Create a bounded streaming migration archive after the source queue pauses."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import time

ROOT = Path('/root/liars_poker')
QUEUE = ROOT/'artifacts/showdown_rank6_rotation_20261028'
OUT = ROOT/'archive_receipts/showdown_migration_20261030'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def collect():
    paths = set()
    for directory in ('liars_poker', 'scripts', 'configs', 'tests'):
        paths.update(p for p in (ROOT/directory).rglob('*')
                     if p.is_file() and p.suffix in ('.py', '.json', '.sh'))
    paths.update(p for p in ROOT.iterdir() if p.is_file() and p.suffix in ('.toml', '.txt', '.md'))
    selected = [ROOT/'artifacts/showdown_rank6_2v2_2m_20261028']
    selected += [QUEUE/n for n in ('2v3-hybrid', '2v4-hybrid', '3v2', '3v3-hybrid', '4v2-hybrid')]
    for run in selected:
        checkpoint = run/'latest_checkpoint.pt.zst'
        assert checkpoint.is_file() and checkpoint.stat().st_size > 1000000
        paths.add(checkpoint)
        if (run/'action_value_model.pt').exists():
            paths.add(run/'action_value_model.pt')
    # Retain histories/metadata, but no benchmark checkpoints, per-game draw arrays,
    # decompression scratch, or old policy snapshots.
    evidence_roots = [QUEUE] + list((ROOT/'artifacts').glob('showdown_rank6_2v2*'))
    for root in evidence_roots:
        paths.update(p for p in root.rglob('*') if p.is_file()
                     and not p.is_symlink() and p.suffix in ('.json', '.jsonl', '.log'))
    policy_runs = selected + [QUEUE/n for n in ('2v3','2v4','3v3','4v2')]
    policy_runs += list((ROOT/'artifacts').glob('showdown_rank6_2v2*'))
    for run in set(policy_runs):
        complete = sorted(p.parent for p in (run/'snapshots').glob('*/READY.json'))
        if complete:
            paths.update(p for p in complete[-1].rglob('*') if p.is_file())
    return sorted(paths)

if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    while not (QUEUE/'migration_pause_20261030.json').exists():
        time.sleep(2)
    with (QUEUE/'owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert (QUEUE/'PAUSE').exists()
        assert json.loads((QUEUE/'rotation.json').read_text())['stage']=='paused'
        paths = collect()
        manifest = [dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=sha(p)) for p in paths]
        (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2))
        archive = OUT/'showdown_migration.tar.zst'
        with archive.open('wb') as output:
            proc = subprocess.Popen(['zstd','-q','-3','-T2','-c'], stdin=subprocess.PIPE, stdout=output)
            try:
                with tarfile.open(fileobj=proc.stdin, mode='w|') as tar:
                    for path in paths:
                        tar.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
                    tar.add(OUT/'manifest.json', arcname='migration_manifest.json')
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError('Archive compression failed')
        result=dict(archive=str(archive), bytes=archive.stat().st_size, sha256=sha(archive),
                    files=len(paths), input_bytes=sum(p['bytes'] for p in manifest), completed_unix=time.time())
        (OUT/'result.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
