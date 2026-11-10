"""Read-only progress reconstructed from durable artifacts, not stale stage fields."""
import argparse,gzip,json,time,shutil
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
LOG_CACHE={}

def read(path):
    return json.loads(path.read_text()) if path.exists() else {}

def column_times(root):
    path=root/'rotation.log';key=str(path)
    cache=LOG_CACHE.setdefault(key,dict(offset=0,columns={}))
    if not path.exists():return {}
    if path.stat().st_size<cache['offset']:cache.update(offset=0,columns={})
    with path.open('rb') as f:
        f.seek(cache['offset'])
        while True:
            pos=f.tell();line=f.readline()
            if not line or not line.endswith(b'\n'):f.seek(pos);break
            try:r=json.loads(line)
            except (ValueError,UnicodeDecodeError):continue
            if not isinstance(r,dict) or not all(k in r for k in ('column','active_seconds','fresh_histories')):continue
            c=cache['columns'].setdefault(r['column'],dict(base=0,last=0,fresh=0))
            if r['fresh_histories']<c['fresh'] or r['active_seconds']<c['last']:c['base']+=c['last']
            c.update(last=r['active_seconds'],fresh=r['fresh_histories'])
        cache['offset']=f.tell()
    return {name:v['base']+v['last'] for name,v in cache['columns'].items()}

def bundle(root):
    config=read(root/'config.json');status=read(root/'status.json');rotation=read(root/'rotation.json')
    times=column_times(root);columns={};solves={};scores={}
    for p in sorted((root/'columns').glob('*/manifest.json')):
        m=read(p);r=read(p.parent/'progress.json');complete=m.get('complete',False)
        done=m['shape'][0] if complete else r.get('completed_histories',0)
        if status.get('stage')=='continuation' and status.get('column')==p.parent.name:done=max(done,status.get('completed_histories',0))
        columns[p.parent.name]=dict(name=p.parent.name,complete=complete,done=done,total=m['shape'][0],
                                    seconds=times.get(p.parent.name,r.get('active_seconds',0)),rate=r.get('histories_per_second'))
    for p in sorted((root/'solves').glob('*/updates.jsonl')):
        rows=[]
        for line in p.read_text().splitlines():
            try:rows.append(json.loads(line))
            except ValueError:pass
        if rows:
            # Resume can repeat an interrupted update; display each saved index once.
            unique={r['iteration']:r for r in rows};r=rows[-1]
            solves[p.parent.name]=dict(name=p.parent.name,done=r['iteration'],
                total=config.get('diagnostic_updates',1000) if p.parent.name.startswith('attack_') else config.get('updates',2000),
                seconds=sum(v['seconds'] for v in unique.values()),update_seconds=r['seconds'],
                complete=(p.parent/'complete.json').exists())
    for p in sorted((root/'evaluations').glob('*/summary.json')):
        r=read(p);name=p.parent.name;strong=name.startswith('attack_');number=int(name.split('_')[-1])
        scores[name]=dict(name=name,target=r['target'],iteration=number,strong=strong,
            label='Frozen baseline' if number==0 else f'Candidate {number}',
            games=r['games'],win_rate=r['win_rate'],low=r['low'],high=r['high'])
    baseline=read(root/'baseline_evaluation.json')
    if baseline:
        for target,key,index in ((0,'p_second',1),(1,'p_first',0)):
            lo,hi=baseline['seat_ci95'][index];name=f'p{target+1}_00'
            scores[name]=dict(name=name,target=target,iteration=0,strong=False,label='Frozen baseline',
                games=baseline['games_per_seat'],win_rate=1-baseline[key],low=1-hi,high=1-lo)
    tasks=[]
    def task(kind,name,label,target=None,iteration=0):
        data=(columns if kind=='column' else solves if kind=='solve' else scores).get(name,{})
        total=data.get('total',864501 if kind=='column' else config.get('diagnostic_updates',1000) if name.startswith('attack_') and kind=='solve' else config.get('updates',2000) if kind=='solve' else config.get('eval_games',65536))
        done=data.get('done',data.get('games',0));complete=data.get('complete',done>=total if kind=='score' else False)
        row=dict(kind=kind,name=name,label=label,target=target,iteration=iteration,done=done,total=total,
                 complete=complete,seconds=data.get('seconds',0),unit='histories' if kind=='column' else 'updates' if kind=='solve' else 'games')
        if kind=='score' and data:row['score']=data
        tasks.append(row)
    task('column','selfplay','Shared frozen self-play values')
    task('column','call_p1','Exact CALL menu values for P1')
    task('column','call_p2','Exact CALL menu values for P2')
    current_round=next((i for i in range(1,config.get('max_meta',4)+1)
        if any(f'p{s+1}_{i:02d}' not in scores for s in (0,1))),config.get('max_meta',4)+1)
    for i in range(1,min(current_round,config.get('max_meta',4))+1):
        for seat in config.get('seat_order',[1,0]):
            prefix=f'p{seat+1}';previous='baseline' if i==1 else f'candidate {i-1}'
            task('column',f'd1_{prefix}_{i-1:02d}',f'P{seat+1}: D1 continuation values for {previous}',seat,i)
            task('solve',f'attack_{prefix}_{i-1:02d}',f'P{seat+1}: optimize early attacker against {previous}',seat,i)
            task('score',f'attack_{prefix}_{i-1:02d}',f'P{seat+1}: evaluate {previous} against stronger attacker',seat,i)
            task('solve',f'{prefix}_{i:02d}',f'P{seat+1}: train candidate {i}',seat,i)
            task('score',f'{prefix}_{i:02d}',f'P{seat+1}: evaluate candidate {i} against own D1',seat,i)
    if current_round>config.get('max_meta',4):
        i=config.get('max_meta',4)
        for seat in config.get('seat_order',[1,0]):
            prefix=f'p{seat+1}'
            task('column',f'd1_{prefix}_{i:02d}',f'P{seat+1}: final candidate D1 values',seat,i+1)
            task('solve',f'attack_{prefix}_{i:02d}',f'P{seat+1}: final optimized attacker',seat,i+1)
            task('score',f'attack_{prefix}_{i:02d}',f'P{seat+1}: final stronger evaluation',seat,i+1)
    current=next((t for t in tasks if not t['complete']),None)
    for t in tasks:t['state']='Complete' if t['complete'] else 'In progress' if t is current and rotation.get('allocation')=='meta' and rotation.get('stage')=='running' else 'Checkpointed' if t['done'] else 'Queued'
    # Expose the stronger comparison explicitly even before a fresh column exists.
    comparisons=[]
    for seat in (0,1):
        iterations=sorted({r['iteration'] for r in scores.values() if r['target']==seat})
        for i in iterations:
            comparisons.append(dict(target=seat,iteration=i,label='Frozen baseline' if i==0 else f'Candidate {i}',
                direct=scores.get(f'p{seat+1}_{i:02d}'),strong=scores.get(f'attack_p{seat+1}_{i:02d}')))
    disk=shutil.disk_usage(root)
    return dict(active='meta',client_version=2,views=dict(meta=dict(now=time.time(),status=status,rotation=rotation,
        storage=dict(free_gib=disk.free/2**30,used_gib=disk.used/2**30,total_gib=disk.total/2**30,
            retention=read(root/'storage_status.json'),migration=read(root/'storage_migration_20261102.json').get('stage')),
        tasks=tasks,current=current,current_round=current_round,comparisons=comparisons,scores=list(scores.values()),
        columns=list(columns.values()),solves=list(solves.values()),
        followup=dict(queue=read(root/'long_solve_queue.json'),more_meta=read(root/'more_meta_queue.json'),status=read(root/'long_solve/status.json'),
            scores=[dict(name=p.parent.name,**read(p)) for p in sorted((root/'long_solve/evaluations').glob('*/summary.json'))]))))

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--port',type=int,default=18807);a=p.parse_args()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/views':body=gzip.compress(json.dumps(bundle(a.root)).encode());ctype='application/json';compressed=True
            elif self.path=='/':body=(ROOT/'visuals/showdown_meta_dashboard.html').read_bytes();ctype='text/html; charset=utf-8';compressed=False
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',ctype)
            if compressed:self.send_header('Content-Encoding','gzip')
            self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)))
            self.end_headers();self.wfile.write(body)
        def log_message(self,*_):pass
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()

if __name__=='__main__':main()
