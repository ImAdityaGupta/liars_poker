"""Small read-only dashboard for the four frozen-average evaluations."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import shutil
import time
from scripts.pbs_six_frontier_study import OUT


def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return None


def state():
    config=read(OUT/'frozen_policy.json');rows=[]
    for panel,target in (config or {}).get('panels',{}).items():
        scores=[]
        for seat in (0,1):
            folder=OUT/f'exact/current/{panel}/p{seat}'
            row=read(folder/'score.json') or {}
            row['finished']=sum(1 for _ in (folder/'records').glob('*.json'))
            scores.append(row)
        complete=all('ci95' in r for r in scores)
        mean=sum(r['win_percent'] for r in scores)/2 if complete else None
        half=math.hypot(*[(r['ci95'][1]-r['ci95'][0])/2 for r in scores])/2 if complete else None
        rows.append(dict(panel=panel,target=target,scores=scores,balanced=mean,
                         ci95=[mean-half,mean+half] if complete else None))
    return dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                frozen=config,queue=read(OUT/'queue.json'),worker=read(OUT/'status.json'),
                verified=read(OUT/'checkpoint_verified.json'),results=rows,
                previous=read(OUT/'historical_scores.json'),disk_free_gib=shutil.disk_usage(OUT).free/2**30)


PAGE='''<!doctype html><html><head><meta charset="utf-8"><title>Six-ply frozen-average evaluation</title>
<style>body{background:#111821;color:#e0e8f2;font:16px system-ui;max-width:1150px;margin:30px auto;padding:0 20px}h1{font-size:27px}h2{font-size:20px}p{line-height:1.6;color:#b7c6d9}.box{background:#192432;padding:20px;border-radius:10px;margin:18px 0}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{text-align:left;border-bottom:1px solid #354353;padding:13px 10px}th{color:#a3bddc}pre{white-space:pre-wrap;max-height:220px;overflow:auto;font-size:13px}.muted{color:#9eb1c5}svg{width:100%;height:auto}a{color:#90c7ff}</style></head><body>
<h1>Six-ply: current saved average</h1><p id="identity">Loading frozen policy identity…</p>
<div class="box"><strong id="stage">Loading queue…</strong><p id="clock"></p><p id="safety"></p></div>
<h2>Win rates for the six-ply policy</h2><p>P1 and P2 show the policy's score in that seat. Balanced = their mean. Brackets are 95% sampling intervals. D1 and forced-min-raise D1 are restricted attackers, not equilibrium certificates.</p>
<div class="box"><table><thead><tr><th>Opponent</th><th>Finished tails<br>P1 / P2</th><th>As P1 (%)</th><th>As P2 (%)</th><th>Balanced (%)</th><th>Old source2580<br>balanced (%)</th></tr></thead><tbody id="scores"></tbody></table></div>
<div class="box" id="chart"></div><p>Each sample is a residual public trajectory after exact opening and private-hand integration, with fixed control variates. Finished tails can exceed scored tails while out-of-order trajectories finish; only a complete IID prefix enters the estimate.</p>
<details class="box"><summary>Current worker details</summary><pre id="details"></pre></details>
<script>
const names={N0:'Own D1',N2:'Min-raise twice → D1',H152:'H152', '2x2_50':'2x2_50'};
const score=r=>r&&r.ci95?`${r.win_percent.toFixed(3)} [${r.ci95[0].toFixed(3)}, ${r.ci95[1].toFixed(3)}]`:'—';
async function refresh(){try{const r=await fetch('/api',{cache:'no-store'});if(!r.ok)throw Error(r.status);const d=await r.json(),c=d.frozen;
document.getElementById('identity').textContent=c?`Frozen update ${c.update.toLocaleString()} · Average ${c.average_start+1}–${c.update} (${c.average_updates.toLocaleString()} updates) · Original 2×2 continuation matrices`:'Checkpoint verification in progress';
document.getElementById('stage').textContent=(d.queue?.stage||'Preparing evaluation').replaceAll('_',' ');
document.getElementById('clock').textContent=`Worker event: ${d.worker?.utc||'pending'} · Fetched ${d.utc} · Free disk ${d.disk_free_gib.toFixed(1)} GiB`;
document.getElementById('safety').textContent=d.verified?'Full resumable checkpoint verified; training paused. After all four panels and a verified laptop results backup, this VM will stop with its disk retained.':'Verifying checkpoint and playable average before scoring.';
document.getElementById('details').textContent=JSON.stringify(d.worker,null,2);
document.getElementById('scores').innerHTML=d.results.map(z=>`<tr><td>${names[z.panel]}</td><td>${z.scores.map(s=>`${s.finished}/${z.target}`).join(' · ')}</td><td>${score(z.scores[0])}</td><td>${score(z.scores[1])}</td><td>${score({win_percent:z.balanced,ci95:z.ci95})}</td><td>${score(d.previous?.[z.panel])}</td></tr>`).join('');
const rows=d.results.filter(z=>z.ci95);if(rows.length){let lo=Math.min(49,...rows.map(z=>z.ci95[0])),hi=Math.max(51,...rows.map(z=>z.ci95[1]));lo=Math.floor(lo);hi=Math.ceil(hi);const x=v=>210+(v-lo)/(hi-lo)*690;let s=`<svg viewBox="0 0 970 290" role="img" aria-label="Balanced win rate with 95 percent confidence intervals">`;
for(let v=lo;v<=hi;v++){s+=`<line x1="${x(v)}" x2="${x(v)}" y1="25" y2="225" stroke="${v==50?'#b9c6d8':'#39495d'}" stroke-dasharray="${v==50?'5 4':'0'}"/><text x="${x(v)}" y="250" fill="#c9d5e4" text-anchor="middle">${v}%</text>`;}
rows.forEach((z,i)=>{let y=50+i*48;s+=`<text x="8" y="${y+5}" fill="#e0e8f2">${names[z.panel]}</text><line x1="${x(z.ci95[0])}" x2="${x(z.ci95[1])}" y1="${y}" y2="${y}" stroke="#7fc3ff" stroke-width="3"/><circle cx="${x(z.balanced)}" cy="${y}" r="5" fill="#7fc3ff"/>`;});s+='<text x="555" y="280" fill="#c9d5e4" text-anchor="middle">Six-ply balanced win rate (%) · bars: 95% intervals</text></svg>';document.getElementById('chart').innerHTML=s;}else document.getElementById('chart').textContent='Graph appears after both seats have a scored cohort.';
}catch(e){document.getElementById('stage').textContent='Dashboard fetch failed: '+e.message;}}refresh();setInterval(refresh,10000);
</script></body></html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        api=self.path.split('?')[0]=='/api'
        data=json.dumps(state()).encode() if api else PAGE.encode()
        self.send_response(200);self.send_header('Content-Type','application/json' if api else 'text/html; charset=utf-8')
        self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
    def log_message(self,*args):pass


if __name__=='__main__':ThreadingHTTPServer(('127.0.0.1',18815),Handler).serve_forever()
