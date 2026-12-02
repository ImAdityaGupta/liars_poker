"""Confirm the temporary hardware benchmark bundle contains only task inputs."""
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

p=Path('artifacts/pbs_uniform_six_20261129/pipeline_results/hardware_benchmark_input.tar.gz')
with tarfile.open(p) as tar:
    members=tar.getmembers()
    forbidden=[]
    for m in members:
        path=PurePosixPath(m.name)
        if path.is_absolute() or '..' in path.parts or any(x in m.name.lower() for x in ('.ssh','.config','.env','credential','private_key','api_key')):
            forbidden.append(m.name)
        if m.isfile() and path.suffix in ('.py','.json','.sh','.toml','.txt'):
            data=tar.extractfile(m).read()
            if b'-----BEGIN OPENSSH PRIVATE KEY-----' in data or b'-----BEGIN RSA PRIVATE KEY-----' in data:
                forbidden.append(m.name)
    assert not forbidden, 'Unexpected sensitive paths or private-key payload'
    summary=dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),
        files=len(members),extensions=dict(Counter(PurePosixPath(m.name).suffix for m in members)),
        task_artifacts=[m.name for m in members if m.name.startswith('artifacts/')],
        forbidden_paths=forbidden)
    print(json.dumps(summary,indent=2))
