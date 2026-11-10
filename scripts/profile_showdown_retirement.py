"""Read-only storage/backup inventory. Does not load tensors or modify VM files."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def read(p):
    try: return json.loads(p.read_text())
    except (OSError, ValueError): return {}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('role', choices=['meta', 'forks']); a = ap.parse_args()
    root = Path('/root/liars_poker'); art = root/'artifacts'
    target = art/('showdown_2v5_meta_20261031' if a.role=='meta' else 'showdown_rank6_hybrid45_20261031')
    files=[]; errors=[]
    for base, dirs, names in os.walk(art, followlinks=False):
        for name in names:
            p=Path(base)/name
            try:
                st=p.stat(); files.append((p, st.st_size, st.st_blocks*512, (st.st_dev,st.st_ino)))
            except OSError as e: errors.append(str(e))
    def measure(prefix):
        rows=[x for x in files if x[0].is_relative_to(prefix)]
        unique={x[3]:x for x in rows}
        return dict(files=len(rows), logical=sum(x[1] for x in rows),
                    unique_logical=sum(x[1] for x in unique.values()), allocated=sum(x[2] for x in unique.values()))
    def children(prefix):
        if not prefix.exists():return {}
        return {p.name:measure(p) for p in sorted(prefix.iterdir()) if p.is_dir()}
    policies={}
    for p,size,blocks,inode in files:
        if p.name=='metadata.json':
            directory=p.parent
            if not directory.is_relative_to(target) and not any(w in str(directory) for w in ['showdown_rank6_rotation','showdown_web']):continue
            policies[str(directory.relative_to(art))]=dict(**measure(directory),metadata=read(p).get('spec'))
    checkpoints=[dict(path=str(p.relative_to(art)),bytes=s,allocated=b)
                 for p,s,b,i in files if 'checkpoint' in p.name and s>1024**2]
    textrows=[x for x in files if x[0].suffix in ('.json','.jsonl','.log','.csv','.md','.txt','.yaml','.yml')]
    textunique={x[3]:x for x in textrows}
    results={}
    for p,s,b,i in files:
        if p.name=='summary.json' and ('sampled_evaluation' in p.parts or 'evaluations' in p.parts):
            data=read(p)
            if data:results[str(p.relative_to(art))]={k:data[k] for k in
                ['iteration','games_per_seat','exploitability_estimate','low','high','win_rate','target','games','p_first','p_second','seat_ci95'] if k in data}
    usage=shutil.disk_usage(root)
    groups=defaultdict(list)
    for x in files:
        p=x[0]; rel=p.relative_to(art)
        if 'columns' in rel.parts:cat='continuation_columns'
        elif 'checkpoint' in p.name:cat='resumable_checkpoints'
        elif p.suffix in ('.json','.jsonl','.log','.csv','.md','.txt','.yaml','.yml'):cat='records'
        elif 'sampled_evaluation' in rel.parts or 'evaluations' in rel.parts:cat='evaluation_raw_scores'
        elif 'snapshots' in rel.parts or 'policy_' in str(rel) or 'baseline' in rel.parts or '.policy_components' in rel.parts:cat='policy_exports_and_components'
        else:cat='other'
        groups[cat].append(x)
    categories={}
    for cat,rows in groups.items():
        unique={x[3]:x for x in rows}
        categories[cat]=dict(logical=sum(x[1] for x in rows),unique_logical=sum(x[1] for x in unique.values()),allocated=sum(x[2] for x in unique.values()),files=len(rows))
    state={n:read(target/n) for n in ['rotation.json','status.json','more_meta_queue.json','long_solve_queue.json','config.json']}
    hardware={}
    for key,cmd in [('gpu',['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used,memory.total','--format=csv,noheader']),
                    ('processes',['pgrep','-af','python']),('cpu',['lscpu'])]:
        hardware[key]=subprocess.run(cmd,capture_output=True,text=True).stdout
    for name in ['cpu.max','memory.max']:
        p=Path('/sys/fs/cgroup')/name
        if p.exists():hardware[name]=p.read_text().strip()
    print(json.dumps(dict(role=a.role,time=time.time(),disk=dict(total=usage.total,used=usage.used,free=usage.free),
        state=state,hardware=hardware,artifacts=children(art),target_children=children(target),
        policies=policies,checkpoints=checkpoints,categories=categories,results=results,
        record_bytes=sum(x[1] for x in textunique.values()),
        largest_records=[dict(path=str(x[0].relative_to(art)),bytes=x[1]) for x in sorted(textrows,key=lambda x:x[1],reverse=True)[:12]],
        largest_files=[dict(path=str(x[0].relative_to(art)),bytes=x[1]) for x in sorted(files,key=lambda x:x[1],reverse=True)[:18]],
        errors=errors)))


if __name__=='__main__':main()
