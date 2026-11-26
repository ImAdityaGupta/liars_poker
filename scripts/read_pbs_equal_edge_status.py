"""Compact read-only status and saved-reference consistency check."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT=LAB/'equal_edge_allocation_20261124'


def read(path):return json.loads(path.read_text()) if path.exists() else {}


q=read(OUT/'queue.json');s=read(OUT/'status.json')
print(json.dumps(dict(queue=q.get('stage'),job=q.get('job'),owner=q.get('owner',{}).get('pid'),
                     child=q.get('child',{}).get('pid'),status=s)))
c2=read(LAB/'five_search_20261124/openings/opening4ply/complete.json')
smoke=read(OUT/'smoke_adaptive_equal_c2/opening/complete.json')
if smoke:
    common=['source','code','averaging','max_depth','selection_updates']
    checks={key:smoke['identity'][key]==c2['identity'][key] for key in common}
    assert all(checks.values()),checks
    metrics=smoke['metrics']
    print(json.dumps(dict(reference_checks=checks,edges=metrics['edges'],
                         c2_edges=c2['metrics']['edges'],smoke_seconds=metrics['seconds'],
                         selection_seconds=metrics['selection_seconds'],frontier_depths=metrics['boundary_depths'])))
manifest=read(OUT/'adaptive_equal_c2/manifest.json')
if manifest:
    assert manifest['opening']['updates']==4096
    assert manifest['opening']['source']==c2['identity']['source']
    print(json.dumps(dict(production_identity_valid=True,updates=4096,spec=manifest['spec'])))
