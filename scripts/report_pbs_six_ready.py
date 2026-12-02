"""Read-only concise engineering report; no CUDA initialization."""
import json
from pathlib import Path
from scripts.pbs_six_common import OUT


def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return None


if __name__=='__main__':
    out={}
    for name in ('storage_gate_checks','ready_gate_checks','shape_gate_checks','raw_growth_recovery','child_batching',
                 'state_horizon','nvcomp_export','recovery_memory_check','padded_full_replay','padded_played_policy',
                 'full69_growth_stress_v1_materialization'):
        out[name]=read(OUT/f'{name}.json')
    out['profiles']=[]
    for path in OUT.glob('grown_batch_profile*.json'):
        row=read(path)
        if row:out['profiles'].append(dict(file=path.name,**{k:v for k,v in row.items() if k!='profile'}))
    path=OUT/'full69_growth_stress_v1/training.jsonl'
    if path.exists():
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        out['recent_updates']=[{k:r.get(k) for k in ('update','seconds_per_update','stored_state_gib','pinned_gib','trace_mib','disk_free_gib')} for r in rows[-6:]]
    out['production']={name:read(OUT/'production_uniform6_10m_v1'/f'{name}.json') for name in ('launch','status','source')}
    import shutil,time
    out['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());out['disk_free_gib']=shutil.disk_usage(OUT).free/2**30
    print(json.dumps(out,indent=2))
