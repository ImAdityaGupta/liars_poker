"""Record exact research code and input provenance without loading checkpoint tensors."""
import hashlib,json,subprocess,time
from pathlib import Path

files=[
    'scripts/run_pbs55_feature_learning.py','scripts/resume_pbs55_feature_learning.py',
    'scripts/pbs_pipeline_research.py','scripts/pbs_pipeline_runtime.py','scripts/pbs_halfstep_queries.py',
    'scripts/pbs55_query_learning.py','scripts/pbs55_weighted_learning.py','scripts/pbs55_mixed_collection.py',
    'scripts/pbs_two_action.py','scripts/pbs_leaf_refresh.py','scripts/pbs30_sampling.py',
    'scripts/pbs69_claim_order_eval.py','scripts/pbs_budget_precision.py',
    'artifacts/pbs55_pipeline_20261109/model_warm_all.pt',
    'artifacts/pbs55_call_features_20261109/round0001.pt']
rows=[]
for filename in files:
    path=Path(filename);h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    rows.append(dict(path=filename,bytes=path.stat().st_size,sha256=h.hexdigest()))
result=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),files=rows,
    note='Working-tree code hashes are authoritative; unrelated uncommitted experiments exist.')
out=Path('artifacts/pbs55_call_features_20261109/code_manifest.json')
out.write_text(json.dumps(result,indent=2));print(out)
