"""Compact read-only operational/tuning report for the two-game hybrid queue."""
from pathlib import Path
import json
import shutil

ROOT=Path(__file__).resolve().parents[1]/'artifacts/showdown_rank6_hybrid34_20261029'
def read(path):return json.loads(path.read_text()) if path.exists() else {}

if __name__=='__main__':
    result=dict(rotation=read(ROOT/'rotation.json'),free_gib=shutil.disk_usage(ROOT).free/2**30,games={})
    for name in ('3v4-hybrid','4v3-hybrid'):
        run=ROOT/name
        tuning=read(ROOT/('tuning_'+name)/'selected.json')
        evaluation=read(ROOT/('evaluation_'+name+'.json'))
        summary=read(run/'summary.json')
        lines=(run/'training.jsonl').read_text().splitlines() if (run/'training.jsonl').exists() else []
        latest=json.loads(lines[-1]) if lines else {}
        result['games'][name]=dict(batch=tuning.get('batch'),
            sweep=[{k:r[k] for k in ('batch','actual_batch','edges_per_s','peak_GiB')} for r in tuning.get('results',[])],
            evaluation=evaluation,iteration=summary.get('iteration'),
            latest_training={k:latest.get(k) for k in ('iteration','iteration_s','roots_by_player','sampled_claim_edges_by_player','traversal_batch_size')},
            publication=read(run/'publication_loop.json'),checkpoint_exists=(run/'latest_checkpoint.pt.zst').exists())
    print(json.dumps(result,indent=2))
