"""Run a finite transfer profile after the current precision check exits."""
import argparse
import os
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int,required=True);a=p.parse_args()
    while True:
        try:os.kill(a.wait_pid,0)
        except ProcessLookupError:break
        time.sleep(5)
    with (OUT/'cycle_profile.log').open('w') as f:
        code=subprocess.call([sys.executable,'-u','-m','scripts.profile_pbs_stream_cycle'],stdout=f,stderr=subprocess.STDOUT)
    atomic(OUT/'profile_check.json',dict(exit_code=code));sys.exit(code)
