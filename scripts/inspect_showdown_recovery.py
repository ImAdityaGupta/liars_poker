"""Read-only recovery/progress report; run via SSH stdin with a queue role."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

role=sys.argv[1]
base=Path('/root/liars_poker/artifacts')
root=base/({'55':'showdown_rank6_hybrid34_20261029','45':'showdown_rank6_hybrid45_20261031','meta':'showdown_2v5_meta_20261031'}[role])
def read(p):
    return json.loads(p.read_text()) if p.exists() else {}
out=dict(time=time.time(),role=role,free_gib=shutil.disk_usage(root).free/2**30,
         rotation=read(root/'rotation.json'),sessions=subprocess.run(['tmux','list-sessions'],capture_output=True,text=True).stdout,
         gpu=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],capture_output=True,text=True).stdout)
if role=='meta':
    out.update(status=read(root/'status.json'),long_queue=read(root/'long_solve_queue.json'),more_queue=read(root/'more_meta_queue.json'))
    for label,directory in [('scores',root/'evaluations'),('long_scores',root/'long_solve/evaluations')]:
        out[label]=[{**read(p),'name':p.parent.name} for p in sorted(directory.glob('*/summary.json'))]
else:
    out['games']={}
    for game in (['5v5-hybrid'] if role=='55' else ['5v4-hybrid','4v5-hybrid']):
        p=root/game
        records=[read(q) for q in (p/'sampled_evaluation').glob('*/summary.json')]
        records.sort(key=lambda x:x.get('iteration',0))
        summary=read(p/'summary.json')
        out['games'][game]=dict(summary={k:summary.get(k) for k in ['iteration','status','measured_training_s']},
            publication=read(p/'publication_loop.json'),latest=records[-5:],
            best=min((r for r in records if r.get('games_per_seat',0)>=1048576),key=lambda x:x.get('exploitability_estimate',1),default={}))
print(json.dumps(out))
