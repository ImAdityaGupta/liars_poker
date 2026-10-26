"""Record source provenance and export the first completed publication and tests."""
import hashlib,json,tarfile
from pathlib import Path
from liars_poker.training.average_policy_refit import atomic_json

root=Path('artifacts/cfr69_neural_suffix_20261025')
source=Path('artifacts/cfr69_neural_suffix_source_20261025.tgz')
manifest=json.loads((root/'manifest.json').read_text())
manifest['source_archive']=str(source)
manifest['source_archive_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
atomic_json(root/'manifest.json',manifest)
paths=[root/n for n in ('manifest.json','status.json','training.jsonl','evaluations.jsonl','events.jsonl','q_fit.jsonl','train.log')]
paths += [root/'evaluations',root/'snapshots/00000025i',Path('artifacts/cfr69_neural_suffix_checks_20261025')]
output=Path('artifacts/cfr69_neural_suffix_start_results.tgz')
with tarfile.open(output,'w:gz') as tar:
    for path in paths:
        if path.exists():tar.add(path,arcname=str(path))
print(json.dumps(dict(archive=str(output),bytes=output.stat().st_size,sha256=hashlib.sha256(output.read_bytes()).hexdigest())))
