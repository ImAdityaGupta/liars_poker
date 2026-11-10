"""Read file metadata only; budget latest resumable Showdown runs."""
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def size(path):
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file())


if __name__ == '__main__':
    artifacts = Path('/root/liars_poker/artifacts')
    rotation = artifacts / 'showdown_rank6_rotation_20261028'
    runs = [artifacts / 'showdown_rank6_2v2_2m_20261028']
    runs += [rotation / n for n in ('2v3-hybrid', '2v4-hybrid', '3v2', '3v3-hybrid', '4v2-hybrid')]
    runs += [rotation / n for n in ('2v3', '2v4', '3v3', '4v2')]
    output = []
    for run in runs:
        snapshots = sorted(p for p in (run / 'snapshots').iterdir() if p.is_dir())
        latest = snapshots[-1]
        checkpoint = run / 'latest_checkpoint.pt.zst'
        small = [p for p in run.rglob('*') if p.is_file()
                 and p.suffix in ('.json', '.jsonl', '.log')]
        output.append(dict(run=str(run), checkpoint_bytes=checkpoint.stat().st_size,
                           checkpoint_controller_iteration=read(run/'controller_state.json').get('iteration'),
                           latest_snapshot=str(latest), latest_snapshot_bytes=size(latest),
                           snapshot_files=[dict(name=str(p.relative_to(latest)), bytes=p.stat().st_size)
                                           for p in latest.rglob('*') if p.is_file()],
                           all_snapshots_bytes=size(run/'snapshots'),
                           logs_metadata_bytes=sum(p.stat().st_size for p in small),
                           run_bytes=size(run)))
    print(json.dumps(output, indent=2))
