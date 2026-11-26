"""Live fixed-policy matrices, preserving all previous dashboard routes."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import shutil
from http.server import ThreadingHTTPServer
from scripts.monitor_pbs_gadget import Handler as PreviousHandler
from scripts.control_pbs_frozen_matrix import ROOT,OUT
from scripts.control_pbs_leaf_study import utc
from scripts.pbs_frozen_matrix_report import matrices,ORDER


def read(p):
    try:return json.loads(p.read_text())
    except FileNotFoundError:return {}


def payload():
    data=read(OUT/'result.json');status=read(OUT/'status.json') or read(OUT/'validation_status.json')
    state='not started'
    worker=read(OUT/'worker.json') or read(OUT/'validation_worker.json')
    try:
        path=Path(f'/proc/{worker["pid"]}');command=(path/'cmdline').read_bytes()
        if b'pbs_frozen_matrix' in command:
            st=(path/'stat').read_text().rsplit(')',1)[1].split()[0]
            state='paused' if st in ('T','t') else 'exited' if st=='Z' else 'running'
    except (OSError,KeyError):pass
    if status.get('stage') in ('complete','failed','validation_failed'):state=status['stage']
    balanced,seats=matrices(data.get('pairs',[]))
    return dict(**{k:v for k,v in data.items() if k not in ('utc','status')},utc=utc(),status=status,
        state=state,order=ORDER,balanced=[dict(row=a,column=b,**v) for (a,b),v in balanced.items()],
        seats=[dict(row=a,column=b,**v) for (a,b),v in seats.items()],
        disk_free_gib=shutil.disk_usage(OUT).free/2**30,validation=read(OUT/'smoke.json'))


class Handler(PreviousHandler):
    def do_GET(self):
        route=self.path.split('?')[0]
        if route=='/api/matrix':body=json.dumps(payload(),allow_nan=False).encode();kind='application/json'
        elif route in ('/','/matrix'):
            body=(ROOT/'scripts/pbs_frozen_matrix_dashboard.html').read_bytes();kind='text/html; charset=utf-8'
        else:return super().do_GET()
        try:
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):pass


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--replace-pid',type=int)
    p.add_argument('--port',type=int,default=18813);a=p.parse_args()
    if a.launch:
        if a.replace_pid:
            cmd=Path(f'/proc/{a.replace_pid}/cmdline').read_bytes()
            assert b'scripts.monitor_pbs_gadget' in cmd or b'scripts.monitor_pbs_frozen_matrix' in cmd
            os.kill(a.replace_pid,signal.SIGTERM)
        with (OUT/'dashboard.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.monitor_pbs_frozen_matrix','--port',str(a.port)],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        print(child.pid)
    else:ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
