"""Collect only small H100 benchmark evidence, never solver state or credentials."""
import json
from pathlib import Path
import tarfile
from scripts.pbs_six_common import OUT, sha


def main():
    output = Path('/root/h100-optimization-results.tar.gz')
    candidates = []
    for path in OUT.glob('h100*'):
        if path.is_dir():
            candidates.extend(p for p in path.rglob('*') if p.is_file())
        elif path.is_file():
            candidates.append(path)
    allowed = {'.json', '.jsonl', '.txt', '.log', '.prof', '.csv'}
    selected = [p for p in candidates if p.suffix in allowed and p.stat().st_size < 64 * 2**20]
    logs = [p for p in Path('/root').glob('h100*.log') if p.stat().st_size < 64 * 2**20]
    manifest = []
    with tarfile.open(output, 'w:gz', compresslevel=3) as archive:
        for path in sorted(set(selected + logs)):
            name = ('results/' + str(path.relative_to(OUT))) if path.is_relative_to(OUT) else 'logs/' + path.name
            archive.add(path, arcname=name, recursive=False)
            manifest.append(dict(path=name, bytes=path.stat().st_size, sha256=sha(path)))
    report = dict(archive=str(output), bytes=output.stat().st_size, sha256=sha(output), files=manifest)
    Path('/root/h100-optimization-manifest.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(archive=report['archive'], bytes=report['bytes'], sha256=report['sha256'], files=len(manifest))))


if __name__ == '__main__':
    main()
