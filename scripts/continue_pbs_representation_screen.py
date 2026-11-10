"""Durable sequential follow-up; never overlaps another GPU screen process."""
import sys,time,argparse,subprocess,json
from pathlib import Path
import psutil


def main(a):
    root=Path('/root/liars_poker');out=root/'artifacts/pbs55_representation_screen_20261110'
    try:
        p=psutil.Process(a.wait_pid)
        while p.is_running() and p.status()!=psutil.STATUS_ZOMBIE:time.sleep(15)
    except psutil.NoSuchProcess:pass
    expected=['base','structured','shared','mean','shared_mean','policy_base','policy_structured']
    missing=[f'{n}_s{s}.json' for n in expected for s in (101,202) if not (out/f'{n}_s{s}.json').exists()]
    if missing:raise RuntimeError('First screen incomplete: '+','.join(missing))
    cmd=[sys.executable,'scripts/screen_pbs_representations.py','--seeds','101','202',
        '--candidates','scaled,structured_scaled,density,structured_density,rational,shared_deep,policy_dual']
    with (out/'screen.log').open('ab') as f:subprocess.run(cmd,cwd=root,stdout=f,stderr=f,check=True)
    (out/'all_screens_complete.json').write_text(json.dumps(dict(complete=True)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int,required=True);main(p.parse_args())
