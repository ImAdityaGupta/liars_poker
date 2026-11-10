"""Read-only checkpoint inspection; initialize a new screen's provenance."""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.run_pbs30 import atomic_json

def main():
    source = Path('artifacts/pbs30_20261104/main')
    out = Path('artifacts/pbs30_20261104/recipe_screen')
    out.mkdir(parents=True, exist_ok=True)
    state = torch.load(source/'checkpoint.pt', map_location='cpu', weights_only=False)
    published = torch.load(source/'round0061.pt', map_location='cpu', weights_only=False)
    assert all(torch.equal(v, published['model'][k]) for k, v in state['model'].items())
    info = dict(source=str(source/'checkpoint.pt'), active=state['active'],
                replay_rows=[len(r['last']) for r in state['replay']],
                optimizer_lrs=[g['lr'] for g in state['optimizer']['param_groups']],
                optimizer_step=max(float(s['step']) for s in state['optimizer']['state'].values()),
                model_matches_round61=True)
    atomic_json(out/'source_manifest.json', info)
    atomic_json(source/'status.json', dict(kind='corrected_evaluation_paused_by_user',
                utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                note='Completed blocks and committed attacker caches retained. Recipe screen takes over GPU.'))
    print(json.dumps(info), flush=True)

if __name__ == '__main__':
    main()
