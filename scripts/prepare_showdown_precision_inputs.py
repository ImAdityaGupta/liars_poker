"""Stream only Mu11 replay inputs from the compact archive; never load models."""
import json
from pathlib import Path
import tarfile
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'artifacts/cfr69_mu_archive_20261027/mu_snapshots_logs_resume.tar.zst'
OUT = ROOT / 'artifacts/showdown_rank6_precision_20261027'
PREFIX = 'artifacts/cfr69_mu_meta_20261026/'
WANTED = {PREFIX + p for p in (
    'frozen_s.json', 'solve_mu11/snapshot_04000/complete.json',
    'solve_mu11/snapshot_04000/opening.npy', 'solve_mu11/snapshot_04000/response.npy',
    'evaluation_mu11/optimized_early_d1/p2_first_optimized.npy',
    'release_comparison/m10_first.npy', 'release_comparison/m10_config/frozen_s.json')}

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    found = set()
    target = OUT / 'mu11_replay_inputs.tar.gz'
    with ARCHIVE.open('rb') as raw, zstd.ZstdDecompressor().stream_reader(raw) as decoded:
        with tarfile.open(fileobj=decoded, mode='r|') as source, tarfile.open(target, 'w:gz', compresslevel=1) as dest:
            for member in source:
                if member.name in WANTED:
                    assert member.isfile()
                    dest.addfile(member, source.extractfile(member))
                    found.add(member.name)
    assert found == WANTED, WANTED - found
    print(json.dumps(dict(path=str(target), bytes=target.stat().st_size, files=len(found))))
