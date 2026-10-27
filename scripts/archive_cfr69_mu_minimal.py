"""Package only final mu snapshots, latest checkpoint, logs/results and playable S suffix."""
import hashlib,json,tarfile,time
from pathlib import Path
import zstandard as zstd

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'artifacts/cfr69_mu_meta_20261026'
OUT=ROOT/'artifacts/mu_release_archive'

def main():
    assert json.loads((RUN/'status.json').read_text())['status']=='paused'
    files=set()
    for solve in RUN.glob('solve_mu*'):
        i=int(solve.name[-2:]);final=solve/('snapshot_02000' if i<=7 else 'snapshot_04000')
        assert (final/'complete.json').exists()
        files.update(p for p in final.iterdir() if p.is_file())
        files.update(p for p in solve.iterdir() if p.is_file() and p.suffix in ('.json','.jsonl','.log'))
    files.add(RUN/'solve_mu12/checkpoint.pt')
    for folder in list(RUN.glob('evaluation_*'))+[RUN/'release_comparison',RUN/'table_metadata']:
        files.update(p for p in folder.rglob('*') if p.is_file())
    files.update(p for p in RUN.iterdir() if p.is_file() and p.suffix in ('.json','.jsonl','.log','.txt')
                 and p.name!='archive_manifest.json')
    files.update(p for p in (RUN/'seed_s').iterdir() if p.is_file())
    suffix=ROOT/'artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i/average_policy'
    files.update(p for p in suffix.iterdir() if p.is_file())
    archive=OUT/'mu_snapshots_logs_resume.tar.zst'
    listing=dict(scope='Final mu01-mu12 snapshots, latest mu12 checkpoint, logs/results, metadata, seed prefix and S neural suffix',
                 excluded='Continuation columns, old checkpoints, intermediate snapshots, smoke tests, other policies and source copies',
                 files=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size) for p in sorted(files)],
                 resume_note='Latest solver state is saved. Further meta iterations also need the continuation columns retained on stopped VM 57859537, or a rebuild.')
    manifest=OUT/'minimal_manifest.json';manifest.write_text(json.dumps(listing,indent=2)+'\n')
    with archive.open('wb') as f,zstd.ZstdCompressor(level=9,threads=4).stream_writer(f) as stream:
        with tarfile.open(fileobj=stream,mode='w|') as tar:
            for p in sorted(files):tar.add(p,arcname=p.relative_to(ROOT),recursive=False)
    h=hashlib.sha256()
    with archive.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    result=dict(archive=archive.name,bytes=archive.stat().st_size,sha256=h.hexdigest(),
                files=len(files),raw_bytes=sum(p.stat().st_size for p in files),instance_id=57859537,
                created=time.time(),checkpoint_iteration=4000,resume_requires_remote_columns=True)
    (OUT/'minimal_archive.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
