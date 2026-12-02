"""Read-only compact operational review of the final continuation queue."""
import json
import shutil
import subprocess
from scripts.pbs_continuation_study import OUT,read,atomic
from scripts.pbs_continuation_process import running

q=read(OUT/'queue.json');owner=read(OUT/'launch.json');worker=read(OUT/'worker.json')
status=read(OUT/'status.json');collection=read(OUT/'collection.json')
result=dict(owner_running=running(owner,'scripts.queue_pbs_continuation_games'),
    worker_running=running(worker,'scripts.'+q.get('current',{}).get('module','')),
    owner_pid=owner.get('pid'),worker_pid=worker.get('pid'),queue_stage=q.get('stage'),
    task=q.get('current',{}).get('label'),task_index=q.get('job_index'),total_jobs=q.get('total_jobs'),
    status={k:status.get(k) for k in ['utc','stage','claim','update','updates','completed','requested']},
    saved_labels=sum(1 for _ in (OUT/'data').glob('c*/labels/*.pt')),collection=collection,
    free_gib=shutil.disk_usage(OUT).free/2**30,
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],text=True).strip())
atomic(OUT/'final_checks/launch_status.json',result)
print(json.dumps(result,indent=2))
