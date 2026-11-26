"""Validate a verified migration, then resume the already-authorized queue."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path('/root/liars_poker')
OUT=Path('/root/pbs_full_migration_20261117')


def event(**kw):
    row=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    (OUT/'recovery.json').write_text(json.dumps(row,indent=2))
    print(json.dumps(row),flush=True)


def run():
    deadline=time.time()+7200
    verified=Path('/root/pbs_active_transfer_20261117/pbs_migration_20261117.tar.verified.json')
    while not verified.exists():
        if time.time()>deadline:raise TimeoutError('Migration not verified within two hours; no jobs launched')
        event(kind='waiting_for_verified_migration');time.sleep(30)
    receipt=json.loads(verified.read_text())
    assert receipt['verified'] and receipt['extracted']
    os.chdir(ROOT)
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:args=(proc/'cmdline').read_bytes().split(b'\0')
        except (OSError,PermissionError):continue
        assert not any(arg.endswith(b'/run_pbs_dense_data.py') or arg.endswith(b'/run_pbs_matrix_extension.py')
                       or arg.endswith(b'/run_pbs_n006_d1.py') for arg in args), ('existing worker',proc)
    phases=[
        ('cuda',['scripts/check_cuda_health.py','--out','artifacts/pbs_overnight_review_20261117/runtime.json']),
        ('cpu_tests',['-m','pytest','-q','tests/test_pbs_block_response_service.py',
          'tests/test_pbs_neural_block_d1.py','tests/test_pbs_dense_collection.py','tests/test_pbs_matrix_extension.py']),
        ('gpu_matrix_gates',['scripts/run_pbs_matrix_extension.py','--job','gate']),
        ('gpu_d1_gates',['scripts/run_pbs_n006_d1.py','--gate-only']),
        ('learner_resume',['scripts/run_pbs_dense_data.py','--out','artifacts/pbs_dense_data_20261116',
          '--source','artifacts/pbs_current_half_20261116/checkpoint.pt','--verify-resume']),
    ]
    # A retry of this recovery script need not repeat successful GPU gates.
    passed=set()
    for line in (OUT/'recovery.log').read_text(errors='replace').splitlines():
        try:row=json.loads(line)
        except ValueError:continue
        if row.get('kind')=='validation_passed':passed.add(row['stage'])
    for name in ('gates.json','manifest.json'):
        src=ROOT/'artifacts/pbs_matrix_extension_20261116'/name
        if src.exists() and not (OUT/('original_matrix_'+name)).exists():shutil.copy2(src,OUT/('original_matrix_'+name))
    for stage,args in phases:
        if stage in passed:continue
        if stage=='learner_resume':
            probe=json.loads((ROOT/'artifacts/pbs_dense_data_20261116/probe.json').read_text())
            args+=['--updates',str(probe['selected_updates'])]
        event(kind='validating',stage=stage);started=time.time()
        with (OUT/(stage+'.log')).open('w') as f:
            subprocess.run([sys.executable,'-u',*args],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=900)
        event(kind='validation_passed',stage=stage,seconds=time.time()-started)
    subprocess.run([sys.executable,'scripts/manage_pbs_dense_data.py','dashboard'],check=True)
    subprocess.run([sys.executable,'scripts/run_pbs_matrix_extension.py','--launch'],check=True)
    subprocess.run([sys.executable,'scripts/run_pbs_n006_d1.py','--launch'],check=True)
    event(kind='queue_resumed',sequence=['remaining matrix cell','N006 D1','dense learner'],
          policy_or_training_recipe_changed=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        with (OUT/'recovery.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',__file__],stdin=subprocess.DEVNULL,stdout=f,
                                   stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=child.pid)))
    else:
        try:run()
        except Exception as e:
            event(kind='blocked',error=repr(e));raise
