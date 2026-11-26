"""Small, explicit deployment bundle; no replay buffers or training artifacts."""
import argparse,hashlib,json,tarfile
from pathlib import Path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--updates-only',action='store_true');a=p.parse_args()
    root=Path('artifacts/pbs_pairwise_plan_20261113');dest='artifacts/pbs_pairwise_matrix_20261113'
    files=['scripts/'+name+'.py' for name in ('pbs_broad_eval','pbs_pairwise_search_eval','run_pbs_pairwise_matrix',
        'queue_pbs_pairwise_matrix','monitor_pbs_depth_learning','restart_pbs_pairwise_dashboard','pbs_selective_search')]
    files+=['tests/test_pbs_pairwise_matrix.py']
    archive=root/('queue_update.tar.gz' if a.updates_only else 'queue_deploy.tar.gz')
    with tarfile.open(archive,'w:gz') as tar:
        for path in files:tar.add(path,arcname=path)
        tar.add(root/'canonical_panel.json',arcname=dest+'/canonical_panel.json')
        if not a.updates_only:
            for path in sorted((root/'models').glob('*.pt')):tar.add(path,arcname=dest+'/models/'+path.name)
        for path in sorted(Path(dest+'/historical').glob('*.json')):tar.add(path,arcname=str(path).replace('\\','/'))
    print(json.dumps(dict(path=str(archive),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=files)))
