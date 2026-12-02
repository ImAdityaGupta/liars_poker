"""A second process cannot write an active run; release permits resumption."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
from scripts.pbs_run_lock import exclusive_run,RunBusy


def child(folder):
    try:
        with exclusive_run(folder):pass
    except RunBusy:return 23
    return 0


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--child');a=p.parse_args()
    if a.child:sys.exit(child(a.child))
    with tempfile.TemporaryDirectory(prefix='pbs_lock_') as folder:
        command=[sys.executable,'-m','scripts.check_pbs_run_lock','--child',folder]
        with exclusive_run(folder):assert subprocess.call(command)==23
        assert subprocess.call(command)==0
    print('Exclusive run lock passed: active writer rejected; released writer accepted.')
