"""Retain exact historical pools, separated from new confirmation scores."""
import json,shutil
from pathlib import Path
import numpy as np
from scripts.run_pbs_pairwise_matrix import score,COEFF

def main():
    source=Path('artifacts/pbs_pairwise_plan_20261113');out=Path('artifacts/pbs_pairwise_matrix_20261113/historical');out.mkdir(parents=True,exist_ok=True)
    for tag,path in [('A011','A/A11_pool.json'),('B005','B/B05_pool.json')]:shutil.copyfile(source/path,out/f'{tag}_H152.json')
    rows=[json.loads(p.read_text()) for p in sorted((source/'legacy').glob('confirmation_*.json'))]
    assert len(rows)==4 and len({r['seed'] for r in rows})==4
    combined=dict(scores=[[],[]],controls=[[],[]],control_names=['neural','call','hybrid_rollout_1024'])
    for r in rows:
        assert r['model_round']==30
        for s in (0,1):
            combined['scores'][s]+=r['scores'][s]
            ix=[0,1,r['control_names'].index('hybrid_rollout_1024')]
            combined['controls'][s]+=np.asarray(r['controls'][s])[:,ix].tolist()
    combined.update(agent='L030',opponent='H074',historical=True,complete=True,games_per_seat=512,
        seeds=[r['seed'] for r in rows],estimates=dict(combined_1024=score(combined,[0,1,2],COEFF)))
    (out/'L030_H074.json').write_text(json.dumps(combined,indent=2))
    print(json.dumps(combined['estimates']))

if __name__=='__main__':main()
