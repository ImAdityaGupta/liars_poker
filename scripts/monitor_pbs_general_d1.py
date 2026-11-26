"""Own-D1 dashboard: explicit sampling, targets, stage and uncertainty."""
import argparse,json,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from plotly.offline import get_plotlyjs

PAGE='''<!doctype html><html><head><meta charset="utf-8"><title>Own-D1 · search policies</title>
<style>body{background:#101722;color:#e3edf8;font:16px system-ui;max-width:1300px;margin:24px auto;padding:0 16px}h1{font-size:28px}.card{background:#192433;border:1px solid #30445c;border-radius:12px;padding:20px;margin:16px 0}p{line-height:1.5}.muted{color:#aabbd0}td,th{padding:12px;border-bottom:1px solid #30445c;text-align:left}table{width:100%;border-collapse:collapse}.plots{display:grid;grid-template-columns:1fr 1fr}.plot{height:420px;min-width:0}pre{white-space:pre-wrap;font-size:13px}progress{width:100%;height:16px}.error{color:#ffc37e}@media(max-width:850px){.plots{display:block}}</style><script src="/plotly.js"></script></head>
<body><h1>Own-D1 · HALF0, GSG and A011</h1><p class="muted">Frozen policies · exact current-block iterate mixture · eight weighted past-draw particles · independent whole-game scoring</p>
<div class="card"><h2 id="stage">Connecting…</h2><p id="detail"></p><progress id="progress" max="1"></progress><p id="fresh" class="muted"></p><p id="error" class="error"></p></div>
<div class="card"><h2>Each policy against its own attacker</h2><p>Values are the <b>defender's win rates</b>. The primary estimate uses exact compatible-hand integration and a one-reply action control with fixed coefficient 1. Confidence intervals describe scoring noise; they do not cover weakness from the finite attacker model.</p>
<table><thead><tr><th>Policy</th><th>P1 win rate [95% CI]</th><th>P2 win rate [95% CI]</th><th>D1 gap [95% CI]</th></tr></thead><tbody id="scores"></tbody></table>
<p class="muted">Gap = 100% − P1 wins − P2 wins. This is an approximate-D1 diagnostic, not certified exploitability. Complete cohorts are scored in a fixed order; the first few samples are exploratory.</p>
<label><input type="checkbox" id="logx"> Log trajectory axis</label>
<div class="plots"><div id="p1" class="plot"></div><div id="p2" class="plot"></div></div>
<p class="muted">X = completed independent public trajectories in this seat. Y = cumulative defender win rate, %. These curves are precision accumulation for fixed policies, not learning progress. Drag or wheel to zoom; double-click to reset.</p></div>
<div class="card"><h2>What the GPU is doing</h2><p>1. Integrate a shared opening solve. 2. Stream independent scoring openings and retain only surviving subtrees. 3. Construct pure D1 choices as needed, batching compatible public beliefs. 4. Score complete games and checkpoint them. The queue rotates after 4, 8, 16, 32 and 64 trajectories per seat.</p>
<p>A011 retains its archived 4096/2048/512 update schedule. HALF0 and GSG retain 512. Full-budget checks rejected larger A011 batches: its learned queries retain the deployed single-PBS shape. GSG growth and hand compression are unchanged. Shared opening banks live in RAM; a process restart may replay that setup, while finished scores and query caches survive.</p><pre id="event"></pre></div>
<script>const $=id=>document.getElementById(id);let busy=false,last=null;const fmt=x=>Number(x).toFixed(2),cell=s=>!s?'Pending':fmt(s.win_percent)+'% '+(s.ci95?'['+s.ci95.map(fmt).join(', ')+']':'[needs more samples]')+' · n='+s.n;
function plots(d){for(let seat=0;seat<2;seat++){let traces=Object.entries(d.results?.curves||{}).map(([tag,s])=>({name:tag,x:(s[seat]||[]).map(z=>z.n),y:(s[seat]||[]).map(z=>z.win_percent),mode:'lines+markers',error_y:{type:'data',array:(s[seat]||[]).map(z=>z.ci95[1]-z.win_percent),visible:true}}));Plotly.react('p'+(seat+1),traces,{title:'Defender P'+(seat+1)+' vs own D1',paper_bgcolor:'#192433',plot_bgcolor:'#192433',font:{color:'#e3edf8'},margin:{l:80,r:20,t:65,b:85},xaxis:{title:'Completed public trajectories (n)',type:$('logx').checked?'log':'linear',tickformat:',d',gridcolor:'#34475d',minor:{showgrid:true,gridcolor:'#25364a'},automargin:true},yaxis:{title:'Defender win rate (%)',ticksuffix:'%',gridcolor:'#34475d',minor:{showgrid:true,gridcolor:'#25364a'},automargin:true},uirevision:'own-d1-'+$('logx').checked,dragmode:'zoom',legend:{orientation:'h',y:1.12}},{responsive:true,scrollZoom:true,displaylogo:false});}}
async function refresh(){if(busy)return;busy=true;try{const d=await(await fetch('/api/state')).json();last=d;let s=d.status||{};$('stage').textContent=(s.target?s.target+' · ':'')+String(s.kind||'Waiting for worker').replaceAll('_',' ')+(d.alive?'':' · worker not running');$('detail').textContent=[s.seat!==undefined?'Defender P'+(s.seat+1):'',s.index!==undefined?'trajectory '+(s.index+1):'',s.last!==undefined?'latest claim '+(s.last+1):'',s.update!==undefined?'CFR update '+s.update+'/'+s.updates:'',s.batch?'batch '+s.batch:'',(d.results?.completed||0)+' completed scores'].filter(Boolean).join(' · ');$('progress').value=s.updates?(s.update||0)/s.updates:0;$('fresh').textContent='Last event '+(s.utc||'pending')+' · fetched '+new Date().toLocaleTimeString();$('error').textContent=s.error||'';$('scores').innerHTML=['HALF0','GSG','A011'].map(tag=>{let z=d.results?.scores?.[tag]||{},g=z.gap;return '<tr><td>'+tag+'</td><td>'+cell(z[0])+'</td><td>'+cell(z[1])+'</td><td>'+(g?fmt(g.percent)+'% ['+g.ci95.map(fmt).join(', ')+']':'Pending')+'</td></tr>';}).join('');$('event').textContent=JSON.stringify(s,null,2);plots(d);}catch(e){$('stage').textContent='Connection error';$('error').textContent=String(e);}finally{busy=false;}}
$('logx').onchange=()=>last&&plots(last);refresh();setInterval(refresh,5000);</script></body></html>'''

def main(a):
    root=Path(a.out);js=get_plotlyjs().encode()
    def read(name):
        try:return json.loads((root/name).read_text())
        except (OSError,ValueError):return None
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path=self.path.split('?')[0]
            if path=='/api/state':
                pid=(read('worker_pid.json') or {}).get('pid',-1);p=Path(f'/proc/{pid}/status')
                alive=p.exists() and 'Z (zombie)' not in p.read_text()
                status=read('status.json') or read('benchmark_status.json') or {}
                optimization=read('optimization_status.json') or {}
                preserving=read('preservation_status.json') or {}
                stopped=alive and 'T (stopped)' in p.read_text()
                if stopped:
                    status=dict(status,kind='paused_for_evaluator_optimization')
                    if optimization.get('running'):status=dict(optimization)
                    elif preserving:status=dict(preserving)
                elif preserving.get('kind') in ('preserving_opening','opening_array_verified'):
                    status=dict(preserving)
                body=json.dumps(dict(status=status,results=read('results.json'),manifest=read('manifest.json'),alive=alive,now=time.time())).encode();kind='application/json'
            elif path=='/plotly.js':body=js;kind='application/javascript'
            else:body=PAGE.encode();kind='text/html; charset=utf-8'
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','max-age=86400' if path=='/plotly.js' else 'no-store');self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('0.0.0.0',a.port),Handler).serve_forever()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_own_d1_20261119');p.add_argument('--port',type=int,default=18810);main(p.parse_args())
