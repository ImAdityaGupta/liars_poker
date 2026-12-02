"""Small live status/results payload, preserving old matrix/research routes."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from http.server import ThreadingHTTPServer
from scripts.monitor_pbs_frozen_matrix import Handler as PreviousHandler
from scripts.pbs_continuation_study import ROOT,OUT,read,atomic
from scripts.control_pbs_leaf_study import identity,same
from scripts.pbs_continuation_process import running

_label_cache=(0.,0)

def saved_label_count():
    global _label_cache
    now=time.monotonic()
    if now-_label_cache[0]>30:
        _label_cache=(now,sum(1 for p in (OUT/'data').glob('c*/labels/*.pt')))
    return _label_cache[1]

def payload():
    queue=read(OUT/'queue.json');owner=read(OUT/'launch.json');state=queue.get('stage','validation / setup')
    if owner and not running(owner,'scripts.queue_pbs_continuation_games') and state=='running':state='owner exited — inspect log'
    fits=[]
    for path in sorted(OUT.glob('fit*/*/group_*.json')):
        if path.name.endswith('_complete.json'):continue
        value=read(path)
        if 'curve' not in value:continue
        # The isolated claim-26 group was a short fit/resume smoke, not a
        # production arm. Production groups start at claim 3 and claim 67.
        if value['claims']==[26]:continue
        fits.append(dict(arm=value['kind'],count=value['count'],claims=value['claims'],
            curve=[dict(step=p['step'],validation=sum(r['weighted_rmse'] for r in p['validation'])/len(p['validation']),
                training=sum(r['weighted_rmse'] for r in p['training'])/len(p['training'])) for p in value['curve']]))
    policies=[]
    for path in sorted(OUT.glob('policy*/*/n*/result.json')):
        value=read(path);precision=read(path.parent.parent/'precision/result.json') if value.get('prefix')==0 else {}
        if precision and all(precision.get('scores',{}).values()):
            value['standard_scores']=value['scores'];value.update(scores=precision['scores'],gap=precision['gap'],gap_ci=precision['gap_ci'],estimator='exact opening + suffix controls')
        else:value['estimator']='integrated private hands + action controls'
        policies.append(value)
    manifest=read(OUT/'data/manifest.json')
    collection=read(OUT/'collection.json')
    collection['pass_completed']=collection.get('completed',0)
    # The collector's pass counter omits saved labels at later claims until
    # it revisits them. Show the retained corpus during dataset expansion.
    collection['completed']=saved_label_count()
    final=OUT/'final';curve=[]
    if (final/'opening_curve.jsonl').exists():
        for line in (final/'opening_curve.jsonl').read_text().splitlines():
            try:curve.append(json.loads(line))
            except json.JSONDecodeError:pass
    final_scores=[]
    for n in (0,1,2):
        row=read(final/f'n{n}/result.json')
        if not row:continue
        precision=read(final/'precision/result.json') if n==0 else {}
        if precision and all(precision.get('scores',{}).values()):
            row.update(scores=precision['scores'],gap=precision['gap'],gap_ci=precision['gap_ci'])
        final_scores.append(row)
    build=read(final/'build_complete.json')
    # Detailed growth allocation belongs in the saved file, not every 4-second
    # dashboard payload (hundreds of thousands of selected node records).
    build={k:v for k,v in build.get('metrics',{}).items() if k!='stages'} if build else {}
    return dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),state=state,status=read(OUT/'status.json'),queue=queue,
        collection=collection,fits=fits,policies=policies,
        checks=read(OUT/'checks.json'),smoke=read(OUT/'smoke_complete.json'),
        opening_benchmark=read(OUT/'benchmark.json'),teacher_benchmark=read(OUT/'teacher_benchmark.json'),
        fit_benchmark=read(OUT/'fit_benchmark.json'),disk_free_gib=shutil.disk_usage(OUT).free/2**30,
        claims=len(manifest.get('claims',{})),sparse_claims=[k for k,v in manifest.get('claims',{}).items() if v['empirical_histories']<8],
        final=dict(selection=read(final/'selection.json'),screen=read(final/'selection_screen.json'),curve=curve,
            scores=final_scores,matches=[read(final/f'matches/{n}/result.json') for n in ('G50','H152','G100','G0','A011')],
            checks={'passed':read(OUT/'final_checks/ready.json').get('passed',False)},build=build))

class Handler(PreviousHandler):
    js=None
    def do_GET(self):
        route=self.path.split('?')[0]
        if route=='/api/games':body=json.dumps(payload(),allow_nan=False).encode();kind='application/json'
        elif route in ('/','/games'):body=(ROOT/'scripts/pbs_continuation_games_dashboard.html').read_bytes();kind='text/html; charset=utf-8'
        elif route=='/games-plotly.js':
            if Handler.js is None:
                from plotly.offline import get_plotlyjs
                Handler.js=get_plotlyjs().encode()
            body=Handler.js;kind='application/javascript'
        else:return super().do_GET()
        try:
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):pass

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--replace-pid',type=int);p.add_argument('--port',type=int,default=18813);a=p.parse_args()
    if a.launch:
        if a.replace_pid:
            cmd=Path(f'/proc/{a.replace_pid}/cmdline').read_bytes()
            assert b'scripts.monitor_pbs_frozen_matrix' in cmd or b'scripts.monitor_pbs_continuation_games' in cmd
            os.kill(a.replace_pid,signal.SIGTERM)
        with (OUT/'dashboard.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.monitor_pbs_continuation_games','--port',str(a.port)],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        atomic(OUT/'dashboard.json',identity(child.pid));print(child.pid)
    else:ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
