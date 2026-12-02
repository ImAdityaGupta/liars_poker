"""Read-only compact monitor for the isolated frontier study."""
import json,time,shutil,math
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from scripts.pbs_six_frontier_study import OUT

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return None

def small_result(path):
    value=read(path)
    if isinstance(value,dict):return {k:v for k,v in value.items() if k not in ('rows','keys')}
    return value

def last_row(path):
    try:
        with path.open('rb') as f:
            f.seek(0,2);size=f.tell();f.seek(max(0,size-65536));lines=f.read().splitlines()
        for line in reversed(lines):
            try:return json.loads(line)
            except ValueError:continue
    except OSError:pass
    return None

def state():
    results=[]
    for p in OUT.glob('eval/*/*/result.json'):
        if p.parent.parent.name.startswith('smoke') or p.parent.parent.name.endswith('_matrixcv'):continue
        if p.parent.parent.name=='six2580' and p.parent.name in ('N0','N2'):continue
        r=read(p)
        if r:results.append(dict(opponent=p.parent.name,**r))
    for prefix in sorted((OUT/'exact').glob('*')):
        if not prefix.is_dir() or prefix.name not in ('p6','refit100','refit200'):continue
        for panel in ('N0','N2','source2580','H152','2x2_50'):
            scores=[read(prefix/f'{panel}/p{s}/score.json') for s in (0,1)]
            if any(scores):
                available=next(r for r in scores if r)
                mean=sum(r['win_percent'] for r in scores)/2 if all(scores) else None
                half=math.hypot(*[(r['ci95'][1]-r['ci95'][0])/2 for r in scores])/2 if all(scores) else None
                results.append(dict(policy=available.get('policy','six2580')+' · exact prefix',opponent=panel,
                    scores=[r or dict(n=0,completed_residuals=sum(1 for _ in
                        (prefix/f'{panel}/p{s}/records').glob('*.json'))) for s,r in enumerate(scores)],
                    n_by_seat=[r['n'] if r else 0 for r in scores],
                    n=min(r['n'] if r else 0 for r in scores),balanced=mean,
                    balanced_ci95=[mean-half,mean+half] if all(scores) else None))
    return dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),status=read(OUT/'status.json'),
        collection=read(OUT/'collection.json'),expanded_collection=read(OUT/'expanded/collection.json'),
        expanded_inputs=read(OUT/'expanded_inputs.json'),audit=read(OUT/'audit.json'),queue=read(OUT/'queue.json'),
        labels=[dict(tag=p.name,completed=sum(1 for _ in (p/'rows').glob('*.pt'))) for p in (OUT/'labels').glob('*')],
        fits=[dict(tag=p.parent.name,**read(p)) for p in OUT.glob('fits/*/report.json')],results=results,
        matrix_selection=read(OUT/'matrix_selection.json'),branch_gate=read(OUT/'branch_gate.json'),
        holdout=small_result(OUT/'holdout/result.json'),refit_test=small_result(OUT/'refit_test/result.json'),
        refit_test_selection=small_result(OUT/'refit_test/selection.json'),teacher_check=read(OUT/'stronger_teacher/report.json'),
        concurrency=read(OUT/'concurrency_benchmark/result.json'),
        branch=last_row(OUT/'branches/warm_refit/training.jsonl'),
        disk_free_gib=shutil.disk_usage(OUT).free/2**30)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split('?')[0]=='/api':data=json.dumps(state()).encode();kind='application/json'
        else:data=Path(__file__).with_name('six_frontier_dashboard.html').read_bytes();kind='text/html; charset=utf-8'
        self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
    def log_message(self,*args):pass

if __name__=='__main__':ThreadingHTTPServer(('127.0.0.1',18815),Handler).serve_forever()
