"""Durable preflight and launch: failures stop before production evaluation."""
import argparse
import os
import subprocess
import sys
import time
import traceback
from scripts.run_pbs_gadget_regularization import OUT,ROOT,event,prepare,read
from scripts.control_pbs_leaf_study import atomic,utc

def main():
    prepare()
    began=time.perf_counter();event(stage='validating_cpu_cuda')
    command=[sys.executable,'-m','pytest','tests/test_pbs_regularized_gadget.py','-q','-p','no:cacheprovider']
    with (OUT/'tests.log').open('w') as log:
        code=subprocess.run(command,cwd=ROOT,stdout=log,stderr=log).returncode
    atomic(OUT/'tests.json',dict(utc=utc(),passed=code==0,exit_code=code,
        test_cases=16,command=command,seconds=time.perf_counter()-began))
    if code:raise RuntimeError('Gadget correctness gates failed; see tests.log')
    event(stage='validating_full_size_handoffs')
    subprocess.run([sys.executable,'-u','-m','scripts.run_pbs_gadget_regularization','--smoke'],cwd=ROOT,check=True)
    assert read(OUT/'smoke.json').get('passed')
    event(stage='launching_evaluation')
    subprocess.run([sys.executable,'-u','-m','scripts.run_pbs_gadget_regularization','--launch'],cwd=ROOT,check=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/'validation.log').open('a') as log:
            proc=subprocess.Popen([sys.executable,'-u','-m','scripts.validate_pbs_gadget'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        atomic(OUT/'worker.json',dict(pid=proc.pid,task='validation',utc=utc()));print(proc.pid)
    else:
        try:main()
        except BaseException:event(stage='failed',error=traceback.format_exc());raise
