"""Install the approved next-cycle fit plans; do not pause or restart training."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from liars_poker.eval.neural_snapshot_queue import atomic_json

def main():
    root=Path('artifacts/showdown_rank6_rotation_20261028')
    state=json.loads((root/'rotation.json').read_text())
    # Fixed intended boundary: fourth cycle, zero-based global visits 15 onward.
    settings=dict(regret_fixed_lr=.0003,regret_train_steps=120,strategy_train_steps=30)
    for name in ('2v4','4v2'):
        plan=dict(first_visit=15,settings=settings,reason='User-approved late fit recipe, 28 October 2026')
        if name=='4v2':
            scores=[json.loads(p.read_text()) for p in (root/name/'sampled_evaluation').glob('*/summary.json')]
            baseline=next(s for s in scores if s.get('iteration')==7000)
            plan['gate']=dict(first_4m_publication=7500,baseline_p2_win=1-baseline['p_first'],margin=.001)
        path=root/name/'next_visit_fit_recipe.json'
        if path.exists() and json.loads(path.read_text())!=plan:raise RuntimeError(f'Conflicting plan: {path}')
        atomic_json(path,plan)
        print(name,json.dumps(plan))
    print('Current queue:',json.dumps(state))
    for path in sorted(root.glob('*/latest_checkpoint.pt.zst')):
        print('Checkpoint:',path,round(path.stat().st_size/2**30,3),'GiB')

if __name__=='__main__':main()
