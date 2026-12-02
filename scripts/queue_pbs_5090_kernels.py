"""Short matched second-5090 test of the portable H100 kernel improvements."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from scripts.pbs_six_common import OUT, atomic, sha


def main():
    os.environ['LD_LIBRARY_PATH'] = '/usr/lib/x86_64-linux-gnu'
    folder = OUT / 'second5090_kernel_v1'
    for module, flags in (
        ('scripts.check_pbs_h100_compute', ['--config', 'null', '--fast-calls']),
        ('scripts.check_pbs_h100_recapture', []),
    ):
        subprocess.run([sys.executable, '-u', '-m', module, *flags], check=True)
    specs = [
        dict(kind='fast_calls', enabled=True),
        dict(kind='measure', label='direct_calls', updates=3),
        dict(kind='transport', slots=2, normalize=False, predecode=False),
        dict(kind='measure', label='direct_calls_async2', updates=3),
        dict(kind='transport', slots=0, normalize=False, predecode=False),
        dict(kind='fast_calls', enabled=False),
        dict(kind='measure', label='old_control', updates=2),
        dict(kind='fast_calls', enabled=True),
        dict(kind='measure', label='direct_repeat', updates=3),
        dict(kind='stop'),
    ]
    with Path('/root/5090_kernel_worker.log').open('w') as log:
        worker = subprocess.Popen([sys.executable, '-u', '-m', 'scripts.benchmark_pbs_h100',
            '--tag', folder.name, '--target-nodes', '1200000', '--pool-gib', '192', '--control'],
            stdout=log, stderr=subprocess.STDOUT)
        started = time.monotonic()
        while not (folder / 'ready.json').exists():
            if worker.poll() is not None:
                raise RuntimeError('Full benchmark stopped during setup; inspect retained log')
            if time.monotonic()-started > 900:
                raise TimeoutError('Setup exceeded 15 minutes; inspect worker, do not duplicate')
            time.sleep(3)
        for i, spec in enumerate(specs):
            atomic(folder / 'requests' / f'{i:03d}.json', spec)
        if worker.wait() != 0:
            raise RuntimeError('Full benchmark failed; saved results retained')
    archive = Path('/root/5090-kernel-results.tar.gz')
    files = [p for p in folder.rglob('*') if p.is_file() and p.suffix in {'.json', '.jsonl', '.txt'}]
    files += [OUT / 'h100_fast_calls_gate.json', OUT / 'h100_recapture_gate' / 'complete.json']
    files += [Path('/root/5090_kernel_worker.log')]
    manifest = []
    with tarfile.open(archive, 'w:gz') as bundle:
        for path in files:
            name = str(path.relative_to(OUT)) if path.is_relative_to(OUT) else path.name
            bundle.add(path, arcname=name, recursive=False)
            manifest.append(dict(path=name, bytes=path.stat().st_size, sha256=sha(path)))
    result = dict(passed=True, archive=str(archive), bytes=archive.stat().st_size,
                  sha256=sha(archive), files=manifest)
    Path('/root/5090-kernel-manifest.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='files'}), flush=True)


if __name__ == '__main__':
    main()
