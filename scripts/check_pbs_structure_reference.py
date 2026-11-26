"""Check whether the matched explicit arm reproduces saved reference scores."""
import json
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
torch.set_num_threads(1)
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
a=LAB/'opening_idea_study_20261122/projected4k'
b=LAB/'matrix_structure_20261123/explicit'
old=torch.load(a/'opening.pt',map_location='cpu',weights_only=False)
new=torch.load(b/'opening.pt',map_location='cpu',weights_only=False)
errors=[]
for u,v in zip(old,new):
    assert u.row_table.keys()==v.row_table.keys() and u.summaries.keys()==v.summaries.keys()
    for h in u.row_table:errors.append(float((u.row_table[h]-v.row_table[h]).abs().max()))
    for h in u.summaries:
        for x,y in zip(u.summaries[h],v.summaries[h]):errors.append(float((x-y).abs().max()))
def rows(path):return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
ref={(r['seat'],r['index']):r for r in rows(a/'matches.jsonl')}
scores=rows(b/'matches.jsonl')
diffs=[abs(r['controlled']-ref[r['seat'],r['index']]['controlled']) for r in scores]
result=dict(opening_max_error=max(errors),opening_checks=len(errors),matched_games=len(scores),
    controlled_max_error=max(diffs,default=0.),actions_identical=all(r['actions']==ref[r['seat'],r['index']]['actions'] for r in scores),
    reference_games=len(ref),reference=str(a))
(b.parent/'reference_parity.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
