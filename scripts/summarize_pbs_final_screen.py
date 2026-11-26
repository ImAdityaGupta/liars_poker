"""Compact read-only summary of the completed deterministic baseline studies."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'artifacts'
def read(name):return json.loads((root/name).read_text())

curr=read('pbs_shallow_curriculum_20261114/fit/paired_results.json')
print('CURRICULUM',json.dumps(curr['groups']['selected']['fresh_ply4']['both']))
fit=read('pbs_shallow_curriculum_20261114/fit/results.json')
print('CURRICULUM ARMS',json.dumps({k:{q:v.get(q) for q in ('selected_step','seconds')} for k,v in fit['arms'].items()}))
for study in ('pbs_prototype_baseline_20261114','pbs_prototype_callmenu_v2_20261114'):
    r=read(study+'/results.json')
    print(study,json.dumps({k:r.get(k) for k in ('build_seconds','inference_seconds','menu','menu_graph_parity','include_call','include_neutral')}))
audit=read('pbs_baseline_call_floor_20261114/results.json')
print('CALL FLOORS',json.dumps({k:v['fresh'] for k,v in audit['models'].items()}))
