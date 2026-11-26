"""Small read-only local dashboard; offline Plotly, no CDN dependency."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from plotly.offline import get_plotlyjs
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
OUT=Path('artifacts/pbs_sog_20261120')
def read(name):
    try:return json.loads((OUT/name).read_text())
    except (OSError,ValueError):return {}
def lines(name):
    try:return [json.loads(v) for v in (OUT/name).read_text().splitlines() if v.strip()]
    except (OSError,ValueError):return []
def payload():
    events=lines('events.jsonl');rounds=[r for r in events if r.get('stage')=='round_complete']
    statuses=[read('status.json'),read('runtime_gate/status.json'),read('validation_status.json')]
    current=max(statuses,key=lambda r:r.get('utc',''))
    worker=read('worker.json');alive=False
    if worker.get('pid'):
        try:os.kill(worker['pid'],0);alive=True
        except ProcessLookupError:pass
    return dict(time=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),status=read('status.json'),worker_alive=alive,
        validation=current,recipe=read('recipe.json'),rounds=rounds,
        evals=lines('evaluations.jsonl')+lines('runtime_gate/evaluations.jsonl'),bench=lines('benchmarks.jsonl'))
PAGE='''<!doctype html><meta charset="utf-8"><title>SoG-inspired search and learning</title>
<style>body{font:16px system-ui;margin:28px;background:#f6f8fb;color:#17253b}h1{font-size:25px}section{background:white;border:1px solid #d8e0eb;border-radius:9px;padding:18px;margin:16px 0}pre{white-space:pre-wrap;font-size:13px}table{border-collapse:collapse;width:100%}td,th{padding:9px;text-align:left;border-bottom:1px solid #ddd}.muted{color:#53677d}.chart{height:380px}#error{color:#b31d27}button{padding:7px 12px}</style>
<h1>5v5 · deterministic growing resolver</h1><p>Average-policy search · opponent-value handoff constraints · recursive value learning</p>
<p class="muted">SoG-inspired prototype, not a full reproduction or a certified safe policy. No secret CFR-iterate sampling. Win rates below are our agent's, by seat.</p>
<section><b id="stage">Connecting…</b><p id="counters"></p><p id="fresh" class="muted"></p><pre id="detail"></pre><b id="error"></b></section>
<section><h2>Playing strength</h2><p>Round -1 is the new resolver before learning, using A011's value network; it is not the original A011 policy. Round 0 follows the first fit. Independent public trajectories with compatible hands integrated. Error bars: 95% sampling CIs; they do not include attacker error.</p><div id="wins" class="chart"></div><table><thead><tr><th>Round</th><th>Opponent</th><th>Seat</th><th>Win rate [95% CI]</th><th>Trajectories</th></tr></thead><tbody id="scores"></tbody></table></section>
<section><h2>Value learning</h2><p>Held-out PBS groups, before and after fitting. Lower error is useful, but is not a strength certificate.</p><div id="loss" class="chart"></div></section>
<section><h2>Measured GPU throughput</h2><p>Two-ply microbenchmarks; each line uses one CFR update budget. The first sweep used 32 updates and the extended sweep used 64: their PBS/s rates are not directly comparable. Setup is excluded. Production teachers use grown trees, 512 updates and a batch cap of 64; actual batches can be smaller.</p><div id="speed" class="chart"></div></section>
<details><summary>Recipe and exact current event</summary><pre id="recipe"></pre></details>
<script src="/plotly.js"></script><script>
const config={responsive:true,scrollZoom:true,displaylogo:false};
function layout(x,y,extra={}){return {margin:{l:75,r:25,t:20,b:65},uirevision:'keep',xaxis:{title:{text:x},showgrid:true,minor:{showgrid:true}},yaxis:{title:{text:y},showgrid:true,minor:{showgrid:true}},legend:{orientation:'h'},...extra}}
function fmt(v){return v==null?'—':v.toFixed(2)}
async function refresh(){try{let d=await(await fetch('/api/state',{cache:'no-store'})).json();let s=Object.keys(d.status).length?d.status:d.validation;
document.getElementById('stage').textContent=(s.stage||'Preparing')+' · round '+(s.round??'—');
document.getElementById('fresh').textContent='Latest event '+(s.utc||'—')+' · fetched '+d.time;
document.getElementById('counters').textContent=d.rounds.length+' completed rounds · '+d.rounds.reduce((a,r)=>a+(r.new_labels||0),0)+' new labels · '+d.evals.length+' completed evaluation panels';
document.getElementById('detail').textContent=JSON.stringify(s,null,2);document.getElementById('error').textContent=s.error||'';
document.getElementById('recipe').textContent=JSON.stringify(d.recipe,null,2);
let groups={},rows='';for(let e of d.evals){for(let [seat,v] of Object.entries(e.scores)){let key=e.opponent+' / '+seat;(groups[key]??=[]).push({round:e.round,...v});rows+='<tr><td>'+e.round+'</td><td>'+e.opponent+'</td><td>'+seat+'</td><td>'+fmt(v.win_percent)+'% ['+(v.ci95?v.ci95.map(fmt).join(', '):'not estimated')+']</td><td>'+v.n+'</td></tr>'}}
document.getElementById('scores').innerHTML=rows;
Plotly.react('wins',Object.entries(groups).map(([name,v])=>({name,x:v.map(z=>z.round),y:v.map(z=>z.win_percent),mode:'lines+markers',error_y:{type:'data',array:v.map(z=>z.ci95?z.ci95[1]-z.win_percent:0),visible:true}})),layout('Completed learning round','Our win rate (%)'),config);
Plotly.react('loss',['heldout_before','heldout_after','train_rmse'].map(name=>({name,x:d.rounds.map(r=>r.round),y:d.rounds.map(r=>r.fit[name]),mode:'lines+markers'})),layout('Completed learning round','Per-hand value RMSE',{yaxis:{type:'log',title:{text:'Per-hand value RMSE (log)'},showgrid:true,minor:{showgrid:true}}}),config);
let b={};for(let r of d.bench.filter(x=>x.stage==='timing')){let key='last '+r.last+' / '+(r.fused?'batched neural':'per-claim neural')+' / '+(r.updates??'unknown')+' updates / refresh '+(r.refresh??'unknown')+' / chunk '+(r.chunk??'unknown');(b[key]??=[]).push(r)}
Plotly.react('speed',Object.entries(b).map(([name,v])=>{v.sort((a,b)=>a.batch-b.batch);return {name,x:v.map(r=>r.batch),y:v.map(r=>r.roots_per_second),mode:'lines+markers',customdata:v.map(r=>[r.updates,r.seconds,r.setup_seconds,r.peak_gib]),hovertemplate:'Batch %{x}<br>%{y:.2f} solved PBS/s<br>%{customdata[0]} CFR updates<br>Solve %{customdata[1]:.3f}s; setup %{customdata[2]:.3f}s<br>Peak %{customdata[3]:.2f} GiB<extra>%{fullData.name}</extra>'}}),layout('Independent PBSs per batch','Solved PBSs / second (budget-specific)',{height:520,margin:{l:75,r:25,t:20,b:150},legend:{orientation:'h',y:-.3,font:{size:10}}}),config);
}catch(e){document.getElementById('error').textContent=String(e)}}refresh();setInterval(refresh,10000);
</script>'''
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith('/api/state'):body=json.dumps(payload()).encode();kind='application/json'
        elif self.path=='/plotly.js':body=get_plotlyjs().encode();kind='application/javascript'
        else:body=PAGE.encode();kind='text/html; charset=utf-8'
        self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    def log_message(self,*args):pass
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=18811);p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        OUT.mkdir(exist_ok=True,parents=True)
        with (OUT/'dashboard.log').open('a') as f:q=subprocess.Popen([sys.executable,__file__,'--port',str(a.port)],stdout=f,stderr=f,start_new_session=True,stdin=subprocess.DEVNULL)
        print(json.dumps(dict(pid=q.pid,port=a.port)))
    else:ThreadingHTTPServer(('0.0.0.0',a.port),Handler).serve_forever()
