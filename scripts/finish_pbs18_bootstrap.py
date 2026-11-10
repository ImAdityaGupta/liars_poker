"""Evaluate the selected bootstrap model's hidden mixture and verify final policy."""
import json,shutil,subprocess,sys
from pathlib import Path

def main():
    root=Path('artifacts/pbs18_20261103/bootstrap_depth4')
    rows=json.loads((root/'summary.json').read_text());model=rows[-1]['selected_model']
    subprocess.run([sys.executable,'-u','scripts/check_pbs18_bootstrap_retention.py'],check=True)
    retained=json.loads((root/'retention_check/result.json').read_text())
    model=retained['selected_model']
    for label,path in [('initial',rows[0]['source_model']),('selected',model)]:
        if label=='selected' and path==rows[0]['source_model']:
            shutil.copytree(root/'initial_deployment',root/'selected_deployment',dirs_exist_ok=True)
            continue
        subprocess.run([sys.executable,'-u','scripts/compare_pbs18_deployment.py','--model',path,
            '--out',str(root/f'{label}_deployment'),'--depths','4','--modes','block_average','block_sample',
            '--seeds','32','--solve-batch','8192'],check=True)
    for mode in ('block_average','block_sample'):
        subprocess.run([sys.executable,'scripts/verify_pbs18_policy_numpy.py',
            '--policy',str(root/'selected_deployment'/f'd4_{mode}_256.pt'),
            '--out',str(root/'selected_deployment'/f'd4_{mode}_256_independent.json')],check=True)
    (root/'finished.json').write_text(json.dumps(dict(selected_model=model,rounds=len(rows),
        exact_primary='selected_deployment/d4_block_average_256_independent.json',
        exact_hidden32='selected_deployment/d4_block_sample_256_independent.json'),indent=2))
    subprocess.run([sys.executable,'scripts/report_pbs18_bootstrap.py'],check=True)

if __name__=='__main__':main()
