"""G50 dashboard with the refit and historical dashboards preserved."""
import argparse
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from scripts.monitor_pbs_large import Handler as PreviousHandler,refit_payload,OUT as HISTORICAL
from scripts.run_pbs_gadget_regularization import ROOT,OUT,REFIT,read
from scripts.control_pbs_leaf_study import utc
from scripts.refit_precision_stats import overlay
from scripts.pbs_dashboard_tails import attach

def payload():
    worker=read(OUT/'worker.json');process='not started'
    try:
        path=Path(f'/proc/{worker["pid"]}')
        command=(path/'cmdline').read_bytes()
        if b'run_pbs_gadget_regularization' in command or b'validate_pbs_gadget' in command:
            state=(path/'stat').read_text().rsplit(')',1)[1].split()[0]
            process='paused' if state in ('T','t') else 'exited' if state=='Z' else 'running'
    except (OSError,KeyError):pass
    panels=[]
    for folder,name,updates,precision in [
        (OUT/'refit','G50: 50/50 gadget',4096,OUT/'precision/refit/result.json'),
        (REFIT/'refit','G100: existing refit',4096,REFIT/'precision/refit/result.json'),
        (HISTORICAL,'Historical 8192: original M',8192,REFIT/'precision/historical_8192/result.json')]:
        for n in (0,1,2):
            scores=folder/f'eval_{updates}/n{n}'
            r=read(scores/'result.json')
            if r:
                p=attach(overlay(r,read(precision)),scores,folder/f'opening_{updates}')
                panels.append(dict(**p,name=name))
    status=read(OUT/'status.json')
    if status.get('stage')=='loading_opening_for_evaluation':
        status={**status,**read(OUT/'refit/status.json')}
    return dict(utc=utc(),status=status,queue=read(OUT/'queue.json'),
        process=process,worker=worker,panels=panels,manifest=read(OUT/'manifest.json'),
        tests=read(OUT/'tests.json'),smoke=read(OUT/'smoke.json'),
        precision_status=read(OUT/'precision_status.json'),free_gib=shutil.disk_usage(OUT).free/2**30)

class Handler(PreviousHandler):
    def do_GET(self):
        route=self.path.split('?')[0]
        if route=='/api/gadget':body=json.dumps(payload(),allow_nan=False).encode();kind='application/json'
        elif route in ('/','/gadget'):
            body=(ROOT/'scripts/pbs_gadget_dashboard.html').read_bytes();kind='text/html; charset=utf-8'
        else:return super().do_GET()
        try:
            self.send_response(200);self.send_header('Content-Type',kind)
            self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)))
            self.end_headers();self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):pass

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--replace-pid',type=int)
    p.add_argument('--port',type=int,default=18813);a=p.parse_args()
    if a.launch:
        if a.replace_pid:
            cmd=Path(f'/proc/{a.replace_pid}/cmdline').read_bytes()
            assert b'scripts.monitor_pbs_large' in cmd or b'scripts.monitor_pbs_gadget' in cmd
            os.kill(a.replace_pid,signal.SIGTERM)
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/'dashboard.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.monitor_pbs_gadget','--port',str(a.port)],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        print(child.pid)
    else:ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
