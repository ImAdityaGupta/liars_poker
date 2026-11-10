"""Read-only compact evidence for an arbitrary Showdown rotation."""
import argparse
import json
from pathlib import Path
import shutil

def read(path):return json.loads(path.read_text()) if path.exists() else {}

def report(root):
    queue=read(root/'active_allocations.json')
    result=dict(rotation=read(root/'rotation.json'),queue=queue,
                free_gib=shutil.disk_usage(root).free/2**30,games={})
    for name in queue.get('allocations',[]):
        run=root/name
        tuning=read(root/('tuning_'+name)/'selected.json')
        warm=read(run/'warm_batch_tuning/selected.json')
        lines=(run/'training.jsonl').read_text().splitlines() if (run/'training.jsonl').exists() else []
        latest=json.loads(lines[-1]) if lines else {}
        result['games'][name]=dict(batch=warm.get('batch',tuning.get('batch')),
            cold_sweep=[{k:r.get(k) for k in ('batch','actual_batch','edges_per_s','peak_GiB')} for r in tuning.get('results',[])],
            evaluation=read(root/('evaluation_'+name+'.json')),
            iteration=read(run/'summary.json').get('iteration'),
            latest_training={k:latest.get(k) for k in ('iteration','iteration_s','roots_by_player','sampled_claim_edges_by_player','traversal_batch_size')},
            publication=read(run/'publication_loop.json'),checkpoint_exists=(run/'latest_checkpoint.pt.zst').exists())
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(report(args.root),indent=2))
