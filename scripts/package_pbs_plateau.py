"""Archive small diagnostic evidence and exact sources, without models or deletion."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile


def main(a):
    if a.verify:
        target=Path(a.verify)
        with tarfile.open(target,'r:gz') as archive:
            manifest=json.load(archive.extractfile('manifest.json'))
            for name,expected in manifest.items():
                raw=archive.extractfile(name).read()
                assert len(raw)==expected['bytes'],name
                assert hashlib.sha256(raw).hexdigest()==expected['sha256'],name
        print(json.dumps(dict(verified=True,files=len(manifest),bytes=target.stat().st_size,
            sha256=hashlib.sha256(target.read_bytes()).hexdigest())))
        return
    if not a.out:raise ValueError('--out is required for packaging')
    out=Path(a.out)
    files=[p for p in out.iterdir() if p.is_file() and p.suffix in ('.json','.jsonl','.log')]
    files+=list(Path('scripts').glob('pbs_plateau*.py'))
    files+=[Path(p) for p in ['scripts/pbs_cfr_avg_numerics.py','scripts/check_cuda_health.py',
        'scripts/package_pbs_plateau.py','scripts/pbs_broad_avg.py','scripts/pbs_representation_runtime.py',
        'scripts/pbs55_query_learning.py','scripts/pbs55_weighted_learning.py','scripts/pbs_representation.py',
        'scripts/pbs_selective_search.py','scripts/pbs_strong_search.py','scripts/run_pbs_depth_learning.py',
        'scripts/pbs_seat_search.py','scripts/pbs_two_action.py','scripts/pbs_compact_runtime.py',
        'scripts/pbs_target_budget_diagnostic.py']]
    files=sorted(set(p for p in files if p.is_file()))
    manifest={str(p):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
    target=out/'diagnostics_small.tar.gz'
    with tarfile.open(target,'w:gz') as archive:
        for p in files:archive.add(p,arcname=str(p),recursive=False)
        raw=json.dumps(manifest,indent=2).encode();info=tarfile.TarInfo('manifest.json');info.size=len(raw)
        archive.addfile(info,io.BytesIO(raw))
    print(json.dumps(dict(path=str(target),bytes=target.stat().st_size,
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),files=len(manifest))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out');p.add_argument('--verify');main(p.parse_args())
