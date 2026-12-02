"""Preserve small restart benchmark evidence, excluding giant transient state."""
import argparse
import json
from pathlib import Path
import tarfile
from scripts.pbs_six_common import OUT, sha


def main(a):
    folder = OUT / a.tag
    required = ('complete.json', 'direct_checkpoint_probe.json', 'direct_restore_probe.json')
    for name in required:
        if not (folder / name).exists():
            raise FileNotFoundError(folder / name)
    files = [p for p in folder.iterdir() if p.is_file() and p.stat().st_size < 64 * 2**20]
    files += [p for p in (OUT / 'direct_checkpoint_gate.json', OUT / 'checkpoint_io_probe.json',
                         OUT / 'checkpoint_io_blake3_probe.json') if p.exists()]
    output = Path(a.output)
    with tarfile.open(output, 'w:gz', compresslevel=1) as archive:
        for p in files:
            archive.add(p, arcname=str(p.relative_to(OUT)), recursive=False)
        for name in ('pro_checkpoint_full.log', 'direct_restore_full.log',
                     'direct_checkpoint_gate_extended.log', 'checkpoint_io_probe.log'):
            p = Path('/root') / name
            if p.exists():
                archive.add(p, arcname='logs/' + name, recursive=False)
    print(json.dumps(dict(bytes=output.stat().st_size, sha256=sha(output),
                          files=[str(p.relative_to(OUT)) for p in files])))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--tag', required=True)
    p.add_argument('--output', default='/root/restart-benchmark-results.tar.gz')
    main(p.parse_args())
