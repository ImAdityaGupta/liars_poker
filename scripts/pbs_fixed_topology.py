"""Reuse selected public edges without repeating selection or solver updates."""
import hashlib
import json
from pathlib import Path
from scripts.pbs_upper_trace import UpperTrace


def load_topology(folder):
    folder=Path(folder)
    manifest=json.loads((folder/'trace.json').read_text())
    source=UpperTrace(folder,manifest['identity'])  # verifies compressed growth records
    items=[dict(item) for stage in source.manifest.get('growth',[]) for item in stage['expansions']]
    histories=[int(item['history']) for item in items]
    if not items or len(set(histories))!=len(items):
        raise ValueError('Empty or duplicated fixed topology')
    canonical=[{k:v for k,v in item.items() if k not in ('plan','batch')} for item in items]
    encoded=json.dumps(canonical,sort_keys=True,separators=(',',':')).encode()
    return items,hashlib.sha256(encoded).hexdigest(),manifest['identity']


def remap_topology(plans,items):
    by_history={h:(pi,bi) for pi,p in enumerate(plans) for bi,h in enumerate(p['histories'])}
    mapped=[]
    for old in items:
        mask=int(old['history']);low=mask&-mask;rest=mask^low
        if not rest:raise ValueError('Expansion has no two-action prefix')
        prefix=low|(rest&-rest)
        pi,bi=by_history[prefix]
        mapped.append(dict(old,plan=pi,batch=bi))
    return mapped
