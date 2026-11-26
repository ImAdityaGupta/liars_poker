"""Start a selected continuation recipe after finite studies, with receipts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def atomic(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)


def main(a):
    assert '/' not in a.tag and '\\' not in a.tag
    out=LAB/a.tag;out.mkdir(exist_ok=True)
    assert not (out/'checkpoint.pt').exists(),'Existing run: inspect before reusing the tag'
    source=LAB/a.source;assert source.is_file()
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
        try:cmd=(proc/'cmdline').read_bytes()
        except OSError:continue
        if any(n in cmd for n in (b'run_pbs_sog_matrix_cycles.py',b'run_pbs_sog_recipe_study.py')):
            raise RuntimeError(f'Another learning/study worker is still present: {proc.name}')
    free=shutil.disk_usage(out).free/2**30
    assert free>=4,f'Insufficient free disk: {free:.2f} GiB'
    command=[sys.executable,'-u','scripts/run_pbs_sog_matrix_cycles.py','--tag',a.tag,
        '--from-checkpoint',a.source,'--cycles','0','--games','48','--labels','4096',
        '--fit-steps','4000','--teacher-updates','128','--teacher-gap','0.01',
        '--teacher-max-updates','256','--d1-games','128','--batch',str(a.batch),'--mixed-span','8',
        '--teacher-extra-edges',str(a.teacher_edges),'--early-extra-edges',str(a.early_edges),
        '--early-plies',str(a.early_plies),'--matrix-step',str(a.matrix_step),'--eval-every',str(a.eval_every)]
    if a.relative_teachers:command.append('--relative-teachers')
    files=['run_pbs_sog_matrix_cycles.py','pbs_sog_matrix_recipe.py','pbs_sog.py',
           'pbs_sog_matrix_value.py','pbs_sog_explicit_choice.py','pbs_sog_fast_choice.py',
           'pbs_sog_counterfactual_choice.py','pbs_sog_batched_teachers.py','pbs_sog_stable_d1.py',
           'pbs_sog_mixed_roots.py','pbs_sog_learning_lab.py','pbs_sog_v2_search.py','run_pbs_sog_small_cycles.py']
    receipt=dict(command=command,tag=a.tag,indefinite=True,final_learning_cycle=None,
        source=str(source),source_sha256=digest(source),
        code_sha256={n:digest(ROOT/'scripts'/n) for n in files},
        disk_free_gib=free,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    if a.dry_run:print(json.dumps(receipt,indent=2));return
    with (out/'worker.log').open('a') as stream:
        process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=stream,
            stdin=subprocess.DEVNULL,start_new_session=True)
    receipt['pid']=process.pid;atomic(out/'worker.json',receipt)
    atomic(LAB/'dashboard_active.json',dict(run=a.tag,phase='learning',reason=a.reason))
    time.sleep(15)
    assert process.poll() is None,'Worker exited during startup; inspect worker.log'
    recipe=json.loads((out/'recipe.json').read_text())
    assert recipe['cycles']==0 and recipe['games']==48 and recipe['matrix_step']==a.matrix_step
    receipt['startup_verified']=True;atomic(out/'worker.json',receipt)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True)
    p.add_argument('--source',default='matrix_cycles_repeat/checkpoint.pt')
    p.add_argument('--early-edges',type=int,default=0);p.add_argument('--early-plies',type=int,default=3)
    p.add_argument('--teacher-edges',type=int,default=4096);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--matrix-step',type=float,default=1.);p.add_argument('--eval-every',type=int,default=2)
    p.add_argument('--relative-teachers',action='store_true');p.add_argument('--dry-run',action='store_true')
    p.add_argument('--reason',default='Selected after finite matched recipe studies')
    main(p.parse_args())
