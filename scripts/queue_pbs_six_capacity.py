"""Finite full-scale capacity gate after the overlay numerical check."""
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event


def main():
    results=[]
    for name,args in [('overlay',['scripts.check_pbs_stream_overlay']),
                      ('full_capacity',['scripts.probe_pbs_streaming_opening','--claims','69','--updates','2',
                                        '--algorithm','ANS','--tag','full69_ans_v1'])]:
        cmd=[sys.executable,'-u','-m',*args]
        start=time.perf_counter()
        with (OUT/f'{name}.log').open('w') as log:
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            event(stage='capacity_check',name=name,pid=child.pid)
            code=child.wait()
        row=dict(name=name,exit_code=code,seconds=time.perf_counter()-start)
        results.append(row);atomic(OUT/'capacity_checks.json',dict(results=results))
        event(stage='capacity_check_finished',**row)
        if code:break


if __name__=='__main__':main()
