"""Compact global-batching validation and performance receipts."""
import json
from scripts.pbs_six_common import OUT

for tag in ('pipeline_grown_global_v1','pipeline_grown_global_async_v1','pipeline_full10m_global_v1'):
    print(tag,flush=True)
    for path in (OUT/f'{tag}_comparison.json',OUT/tag/'complete.json',OUT/tag/'phases.json'):
        if path.exists():
            z=json.loads(path.read_text())
            if 'failures' in z:z['failures']=len(z['failures'])
            if 'rows' in z:z['rows']=[{'update':r['update'],'seconds':r['seconds']} for r in z['rows']]
            print(json.dumps(z),flush=True)

