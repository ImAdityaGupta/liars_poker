"""Laptop-only evaluation dashboard; reads compact observer files, no tensors."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import math
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_six_duel_20261201'

def read(p,default=None):
    try:return json.loads(p.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):return default

def balanced(seats):
    if not all(s and s.get('ci95') for s in seats):return None
    win=sum(s['win_percent'] for s in seats)/2
    half=math.hypot(*[(s['ci95'][1]-s['ci95'][0])/2 for s in seats])/2
    return dict(win_percent=win,ci95=[win-half,win+half])

def state():
    preview=read(OUT/'score_preview.json',{});seats=preview.get('scores',[None,None])
    rows=read(ROOT/'docs/data/pbs_six_matrix_extension_20261201.json',{}).get('pairs',[])
    jobs=[]
    for instance in (63415361,63261329):
        folder=ROOT/f'artifacts/pbs_six_gadgets_20261202/{instance}'
        if folder.exists():jobs.append(dict(instance=instance,status=read(folder/'status.json',{}),
            **read(folder/'score_preview.json',dict(panels=[],tag='six4685' if instance==63415361 else 'six2580'))))
    old=read(ROOT/'artifacts/pbs_six_gadgets_20261202/63261329/status.json') or read(ROOT/'artifacts/pbs_six_g0_20261201/63261329/status.json',{})
    return dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        status=read(OUT/'status.json',{}),scores=seats,balanced=balanced(seats),
        score_utc=preview.get('utc'),old=old,jobs=jobs,
        verified=bool(read(OUT/'duel_validation.json',{}).get('passed')),
        references=[r for r in rows if r['right']!='S6-2580' and r.get('status')=='complete'])

PAGE='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Six-ply policy evaluation</title><style>
body{background:#111821;color:#e2eaf5;font:16px system-ui;max-width:1120px;margin:30px auto;padding:0 20px}h1{font-size:28px}h2{font-size:21px}p{line-height:1.55;color:#b7c7dc}.card{background:#192432;border:1px solid #344353;border-radius:10px;padding:20px;margin:18px 0}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:12px 10px;border-bottom:1px solid #344353}th{color:#a7c3e4}a{color:#91c8ff}.scroll{overflow-x:auto}.warn{color:#ffc67c}svg{width:100%;height:auto}small{color:#a7b8cb}code{font-size:14px}#stage{font-size:21px;font-weight:650}
</style></head><body><h1>Six-ply: 4,685 vs 2,580</h1>
<p>Two saved average policies, using the original 2×2 continuation matrices. All live win rates below are for <b>S6-4685</b>.</p>
<div class="card"><div id="stage">Loading…</div><p id="clock"></p><p id="gpu"></p><small>Queue: 32 residual paths per seat, then 128. Checkpoints retained; training paused.</small></div>
<h2>Current direct matchup</h2><div class="card scroll"><table><thead><tr><th>Seat</th><th>Finished / target</th><th>Scored paths</th><th>S6-4685 win % [95% CI]</th></tr></thead><tbody id="scores"></tbody></table></div>
<div class="card" id="plot"></div>
<p>The opening is integrated exactly; remaining paths use private-hand integration and fixed control variates. Finished paths can exceed scored paths while earlier samples are unfinished. Balanced gives equal weight to each seat. These are head-to-head scores, not exploitability.</p>
<h2>Added G50 / G100 queue</h2><div class="card"><p id="jobs"></p><div class="scroll"><table><thead><tr><th>Match</th><th>P1 finished / target<br><small>included in estimate</small></th><th>P2 finished / target<br><small>included in estimate</small></th><th>P1 win % [95% CI]</th><th>P2 win % [95% CI]</th></tr></thead><tbody id="extra"></tbody></table></div><p>Finished paths measure progress. Estimates include only consecutive completed samples in their original random order, so their counts can stay fixed while other paths finish. This avoids bias toward faster paths. Both GPUs score G50 and G100, then stop after verified backups.</p></div>
<h2>Completed reference matchups</h2><div class="card scroll"><table><thead><tr><th>Policy</th><th>Opponent</th><th>As P1 %</th><th>As P2 %</th><th>Balanced % [95% CI]</th></tr></thead><tbody id="references"></tbody></table></div>
<p><a href="/matrix" target="_blank">Open full policy matrix</a> · <a href="/api" target="_blank">Current numbers as JSON</a></p>
<script>
const fmt=s=>s&&s.ci95?`${s.win_percent.toFixed(3)} [${s.ci95[0].toFixed(3)}, ${s.ci95[1].toFixed(3)}]`:'Pending';
function plot(rows){rows=rows.filter(x=>x.s?.ci95);if(!rows.length)return 'Confidence intervals appear after completed samples.';
let lo=Math.floor(Math.min(49.5,...rows.map(x=>x.s.ci95[0]))*5)/5,hi=Math.ceil(Math.max(50.5,...rows.map(x=>x.s.ci95[1]))*5)/5;
const x=v=>180+((v-lo)/(hi-lo))*690;let svg='<svg viewBox="0 0 940 270" role="img" aria-label="S6-4685 win rate by seat and balanced, with 95 percent confidence intervals">';
const step=(hi-lo)>4?1:.2;for(let v=lo;v<=hi+1e-6;v+=step){svg+=`<line x1="${x(v)}" x2="${x(v)}" y1="15" y2="190" stroke="#34485d"/><text x="${x(v)}" y="218" text-anchor="middle" fill="#b7c7dc">${v.toFixed(1)}</text>`;}
svg+=`<line x1="${x(50)}" x2="${x(50)}" y1="15" y2="190" stroke="#d7e2ef" stroke-dasharray="5 4"/>`;
rows.forEach((r,i)=>{const y=43+i*60;svg+=`<text x="10" y="${y+5}" fill="#e2eaf5">${r.label}</text><line x1="${x(r.s.ci95[0])}" x2="${x(r.s.ci95[1])}" y1="${y}" y2="${y}" stroke="#82c6ff" stroke-width="3"/><circle cx="${x(r.s.win_percent)}" cy="${y}" r="5" fill="#82c6ff"/>`;});return svg+'<text x="525" y="254" text-anchor="middle" fill="#b7c7dc">S6-4685 win rate (%) · bars: 95% sampling intervals</text></svg>';}
async function refresh(){try{let response=await fetch('/api',{cache:'no-store'});if(!response.ok)throw Error(response.status);const d=await response.json();
const stage=d.status.queue||d.status.stage||'Waiting for status';document.getElementById('stage').textContent=stage.replaceAll('_',' ');
const age=(Date.now()-Date.parse(d.status.utc))/1000;const clock=document.getElementById('clock');clock.textContent=`Last observer update: ${d.status.utc||'pending'} · Fetched ${d.utc}${age>120?' · Status is stale; observer may be disconnected':''}`;clock.className=age>120?'warn':'';
document.getElementById('gpu').textContent=`Old GPU: ${d.old.stage==='complete_stopped_disk_retained'?'stopped, disk retained':'see latest status'} · New GPU: ${d.status.stage==='complete_stopped_disk_retained'?'stopped, results backed up':'evaluation queue'} · Policy checks: ${d.verified?'passed':'pending'}`;
document.getElementById('scores').innerHTML=d.scores.map((s,i)=>`<tr><td>${i?'As P2':'As P1'}</td><td>${s?.completed_residuals||0} / 128</td><td>${s?.n||0}</td><td>${fmt(s)}</td></tr>`).join('')+`<tr><td><b>Balanced</b></td><td>—</td><td>Mean of seats</td><td><b>${fmt(d.balanced)}</b></td></tr>`;
document.getElementById('plot').innerHTML=plot([{label:'As P1',s:d.scores[0]},{label:'As P2',s:d.scores[1]},{label:'Balanced',s:d.balanced}]);
document.getElementById('references').innerHTML=d.references.map(r=>`<tr><td>${r.left}</td><td>${r.right}</td><td>${fmt(r.seats?.[0])}</td><td>${fmt(r.seats?.[1])}</td><td>${fmt({win_percent:r.win,ci95:r.ci})}</td></tr>`).join('');
document.getElementById('jobs').textContent=(d.jobs||[]).map(j=>`${j.tag}: ${(j.status.queue||j.status.stage||'queued').replaceAll('_',' ')} (updated ${j.status.utc||'pending'})`).join(' | ');
const progress=s=>`${s?.completed_residuals??s?.n??0} / 128<br><small>${s?.n||0} included</small>`;
document.getElementById('extra').innerHTML=(d.jobs||[]).flatMap(j=>j.panels.map(p=>`<tr><td>${j.tag} vs ${p.panel}</td><td>${progress(p.scores[0])}</td><td>${progress(p.scores[1])}</td><td>${fmt(p.scores[0])}</td><td>${fmt(p.scores[1])}</td></tr>`)).join('');
}catch(e){document.getElementById('stage').textContent='Dashboard read failed: '+e.message;}}
refresh();setInterval(refresh,10000);
</script></body></html>'''

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        route=self.path.split('?')[0]
        if route=='/api':data=json.dumps(state(),allow_nan=False).encode();kind='application/json'
        elif route=='/matrix':data=(ROOT/'docs/figures/pbs_all_frozen_matrix_20261126.svg').read_bytes();kind='image/svg+xml'
        elif route=='/':data=PAGE.encode();kind='text/html; charset=utf-8'
        else:self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)));self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):pass
    def log_message(self,*args):pass

if __name__=='__main__':
    import sys
    if '--launch' in sys.argv:
        import os,subprocess
        env={};seen=set()
        for key,value in os.environ.items():
            if key.upper() not in seen:env[key]=value;seen.add(key.upper())
        with (OUT/'dashboard.log').open('ab') as log:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.monitor_six_duel'],cwd=ROOT,
                env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        print(json.dumps(dict(pid=child.pid,url='http://localhost:18115')))
    else:ThreadingHTTPServer(('127.0.0.1',18115),Handler).serve_forever()
