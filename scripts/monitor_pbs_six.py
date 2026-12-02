"""Small read-only dashboard for six-ply engineering and production progress."""
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import time
import threading
import shutil
from scripts.pbs_six_common import OUT

HISTORY={};LOCK=threading.Lock();PLOTLY=None


def history(path):
    with LOCK:
        item=HISTORY.setdefault(str(path),dict(offset=0,rows=[]))
        if not path.exists():return []
        if path.stat().st_size<item['offset']:item.update(offset=0,rows=[])
        with path.open('rb') as f:
            f.seek(item['offset']);raw=f.read()
        end=raw.rfind(b'\n')+1
        for line in raw[:end].splitlines():
            try:r=json.loads(line)
            except ValueError:continue
            if 'update' not in r or 'seconds_per_update' not in r:continue
            if item['rows'] and r['update']<=item['rows'][-1]['update']:
                item['rows']=[old for old in item['rows'] if old['update']<r['update']]
            categories=r.get('average',{}).get('categories',{})
            compute=(item['rows'][-1]['compute_hours'] if item['rows'] else 0)+r['seconds_per_update']/3600
            item['rows'].append(dict(update=r['update'],phase_update=r['phase_update'],growth=r['growth_stages'],
                compute_hours=compute,average=categories,current=r.get('current',{}).get('categories',{}),
                claims={kind:[round(v,6) for v in r.get(kind,{}).get('claim_percent',[])[:12]] for kind in ('average','current')},
                seconds=round(r['seconds_per_update'],3),state_gib=round(r['stored_state_gib'],3),
                gpu_gib=round(r['gpu_allocated_gib'],3),edges=r['edges'],
                average_start=r.get('average_start'),average_gib=r.get('average_storage_gib',0),
                pinned_gib=round(r.get('pinned_gib',r['stored_state_gib']),3),
                high=categories.get('RankHigh'),pair=categories.get('Pair'),
                two_pair=categories.get('TwoPair'),trips=categories.get('Trips'),
                full_house=categories.get('FullHouse'),quads=categories.get('Quads')))
        item['offset']+=end
        return list(item['rows'])


def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return None


def state():
    checks=[]
    for name in ('checks1','checks2','checks3','capacity_checks','fixed_checks','storage_checks',
                 'integration_checks','transfer_checks','normalization_checks','compact_checks',
                 'prefetch_checks','prefetch_checks_v2','publication_checks','publication_checks_v2',
                 'full_gate_checks','full_gate_checks_v2','full_gate_checks_v3','production_checks','production_checks_v2',
                 'final_gate_checks','storage_gate_checks','ready_gate_checks_before_memory_fix','ready_gate_checks','replay_gate_checks','shape_gate_checks'):
        obj=read(OUT/f'{name}.json') or {}
        for row in obj.get('results',obj.get('rows',[])):
            checks.append({**row,'queue':name})
    probes=[]
    for path in [*OUT.glob('*/timing.json'),*OUT.glob('online_average*/timings.json')]:
        obj=read(path)
        if obj:probes.append(dict(tag=path.parent.name,**obj))
    runs=[]
    for path in OUT.glob('*/status.json'):
        if not (path.parent/'trace.json').exists():continue
        launch=read(path.parent/'launch.json') or {}
        pid=launch.get('pid');alive=None
        if pid:
            try:alive=path.parent.name.encode() in Path(f'/proc/{pid}/cmdline').read_bytes()
            except OSError:alive=False
        pointer=read(path.parent/'restart/LATEST.json') or {}
        generation=pointer.get('generation','')
        protected=int(generation.split('_')[1]) if generation.startswith('update_') else None
        runs.append(dict(tag=path.parent.name,status=read(path),history=history(path.parent/'training.jsonl'),
                         worker_alive=alive,protected_update=protected,execution=read(path.parent/'execution.json')))
    runs.sort(key=lambda r:(r['tag'].startswith('production'),r['tag']))
    production=next((r for r in reversed(runs) if r['tag'].startswith('production')),None)
    audit=read(OUT/'production_dynamics_review.json') or {}
    responses=[]
    for row in audit.get('history',[]):
        responses.append(dict(update=row['update'],current_update=row['current_update'],**{
            kind:[{k:round(v,6) if isinstance(v,float) else v for k,v in q.items() if k!='marginal'} for q in row[kind]]
            for kind in ('average','current')}))
    migration_folder=OUT/'migration_1tb_20261201'
    migration=read(migration_folder/'status.json')
    if migration and migration.get('stage')=='waiting_for_verified_transfer':
        receipts=[read(p) or {} for p in migration_folder.glob('range_*.json')]
        migration['verified_gib']=sum(r.get('length',0) for r in receipts)/2**30
        migration['total_gib']=176629071147/2**30
        frame=OUT/'production_uniform6_fixed10m_20261130/restart/update_00002580_1796081460544674539/frames.bin'
        try:migration['copied_gib']=frame.stat().st_blocks*512/2**30
        except OSError:migration['copied_gib']=0
    return dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),status=read(OUT/'status.json'),runs=runs,
                checks=checks,probes=probes,log=str(OUT),migration=migration,
                responses=dict(source_updates=audit.get('source_updates'),history=responses),
                training=production['status'] if production else None,disk_free_gib=shutil.disk_usage(OUT).free/2**30)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        global PLOTLY
        route=self.path.split('?')[0]
        if route=='/health':
            data=json.dumps(dict(status=read(OUT/'status.json'),migration=read(OUT/'migration_1tb_20261201/status.json'),
                                 disk_free_gib=shutil.disk_usage(OUT).free/2**30)).encode();kind='application/json'
        elif route=='/api':data=json.dumps(state()).encode();kind='application/json'
        elif route=='/plotly.js':
            if PLOTLY is None:
                from plotly.offline import get_plotlyjs
                PLOTLY=get_plotlyjs().encode()
            data=PLOTLY;kind='application/javascript'
        else:data=(Path(__file__).with_name('pbs_six_dashboard.html')).read_bytes();kind='text/html; charset=utf-8'
        self.send_response(200);self.send_header('Content-Type',kind)
        self.send_header('Cache-Control','public, max-age=86400' if route=='/plotly.js' else 'no-store')
        self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def log_message(self,*args):pass


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=18814)
    ThreadingHTTPServer(('0.0.0.0',p.parse_args().port),Handler).serve_forever()
