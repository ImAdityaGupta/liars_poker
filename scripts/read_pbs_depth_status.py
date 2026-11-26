"""Small status/recipe receipt; never load a large checkpoint to report progress."""
import json,time,hashlib,tarfile,argparse,subprocess,shutil
from pathlib import Path

def main(a):
    out=Path(a.out)
    def read(name):
        try:return json.loads((out/name).read_text())
        except (OSError,ValueError):return {}
    summary=read('summary.json');status=read('status.json');config=read('config.json')
    latest=(summary.get('training') or [None])[-1]
    if latest:
        latest={k:latest[k] for k in ('round','training_seconds','cumulative_targets','replay_rows','collection','teacher','fit')}
    result=dict(out=str(out),status=status,active=summary.get('active'),latest=latest,
        evaluations=summary.get('evaluations',[]),free_gib=shutil.disk_usage(out).free/2**30,
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],text=True).strip(),
        config=config,server_time=time.time())
    if a.receipt:
        sources=['scripts/'+s+'.py' for s in ('pbs_broad_avg','pbs_broad_collection','pbs_broad_eval','pbs_selective_search',
            'run_pbs_depth_learning','launch_pbs_depth_learning','monitor_pbs_depth_learning','pbs30_sampling','pbs55_query_learning')]
        sources=[p for p in sources if Path(p).exists()]
        result['source_sha256']={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources}
        with tarfile.open(out/'launch_source.tar.gz','w:gz') as archive:
            for p in sources:archive.add(p,arcname=p)
        (out/'launch_receipt.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--receipt',action='store_true');main(p.parse_args())
