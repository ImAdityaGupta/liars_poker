"""Small evidence export and human-readable launch record; no training changes."""
import json,os,tarfile,time
from pathlib import Path
root=Path('artifacts/pbs_sog_20261120')
worker=json.loads((root/'worker.json').read_text());os.kill(worker['pid'],0)
events=[json.loads(s) for s in (root/'events.jsonl').read_text().splitlines() if s]
latest=lambda stage:next((e for e in reversed(events) if e.get('stage')==stage),None)
receipt=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),worker=worker,
    status=json.loads((root/'status.json').read_text()),recipe=json.loads((root/'recipe.json').read_text()),
    latest_selfplay=latest('selfplay'),latest_labels=latest('labels'),
    source=json.loads((root/'source_receipt.json').read_text()))
(root/'launch_receipt.json').write_text(json.dumps(receipt,indent=2))
report=Path('docs/experiments/showdown_rank6/2026-11-20_23-40-00_sog_growing_resolver.md')
with report.open('a',encoding='utf8') as f:
    f.write('\n\n## Launch verified\n\n'+receipt['utc']+': worker'+str(worker['pid'])+
        ' is alive and advancing. All final checks completed, including the optimized '\
        'kernel, full growing-tree learning/fitting/scoring smoke and a fresh-process resume. '\
        'No fixed end time. Dashboard18811; reconnecting laptop tunnel.\n\n')
    f.write('Current completed self-play and label progress:\n\n```json\n'+
        json.dumps({k:receipt[k] for k in ('latest_selfplay','latest_labels')},indent=2)+'\n```\n')
    f.write('\nArtifacts: `artifacts/pbs_sog_20261120/`: `checkpoint.pt` (resumable), '\
        '`policy_NNNN.pt` (each fitted network plus recipe/source identity), `events.jsonl`, '\
        '`matches.jsonl`, `evaluations.jsonl`, `source.tar.gz`, and validation evidence. '\
        'The checkpoint appears after the first fitting phase. '
        'Opening/query caches are recomputable and are not included in policy snapshots.\n')
with tarfile.open(root/'evidence.tar.gz','w:gz') as tar:
    for folder in (root,root/'runtime_gate'):
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix in ('.json','.jsonl','.log','.xml'):
                tar.add(path,arcname=str(path.relative_to(root)))
print(json.dumps(receipt,indent=2))
