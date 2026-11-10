"""Read-only compact overnight PBS dashboard."""
import argparse,json
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

def transform_result(result,folder):
    return result

HTML=r'''<!doctype html><html><head><meta charset="utf-8"><title>PBS30 learning</title>
<script src="/plotly.js"></script><style>body{background:#101827;color:#e2e8f0;font:16px system-ui;margin:24px auto;max-width:1300px}h1{margin-bottom:6px}small{color:#a8b7cb}section{background:#19243a;padding:16px;border-radius:12px;margin:16px 0}table{width:100%;border-collapse:collapse;font-size:14px}td,th{text-align:right;padding:8px;border-bottom:1px solid #334155}td:first-child,th:first-child{text-align:left}.plot{height:360px}pre{white-space:pre-wrap;max-height:220px;overflow:auto}label{margin-right:20px}.cards{display:flex;gap:24px;flex-wrap:wrap}.cards b{display:block;font-size:25px}a{color:#7dd3fc}</style></head><body>
<h1>30-claim PBS learning</h1><small>Depth-two CFR+ blocks · neural continuation values · fresh defender randomness</small>
<section><div id="state"></div><div class="cards" id="cards"></div><pre id="detail"></pre></section>
<label><input id="logx" type="checkbox">Log x axis</label><label>X axis <select id="axis"><option value="time">Training hours</option><option value="targets">Collected PBS targets</option><option value="round">Learning round</option></select></label><button onclick="resetZoom()">Reset zoom</button>
<section><h3>Measured attack gap</h3><small>100% − P1 defender win% − P2 defender win%. D1 is approximate; intervals cover game sampling only.</small><div class="plot" id="gap"></div></section>
<section><h3>Defender wins by opponent</h3><small>Corrected protocol shown once available; earlier numerical protocols remain in the records below.</small><div class="plot" id="wins"></div></section>
<section><h3>Learning and throughput</h3><div class="plot" id="loss"></div></section>
<section><h3>Evaluation records</h3><table><thead><tr><th>Round / test</th><th>Search updates</th><th>Particles</th><th>Games P1 / P2</th><th>P1 win [95% CI]</th><th>P2 win [95% CI]</th><th>Gap [95% CI]</th></tr></thead><tbody id="rows"></tbody></table></section>
<section><h3>Evaluation queue</h3><pre id="queue"></pre></section>
<section><h3>Recent progress</h3><pre id="events"></pre></section><script>
function showQueue(){let q=data.queue;if(!q)return;document.getElementById('queue').textContent=q.kind+'\n'+(q.note||'')+'\n'+(q.jobs||[]).map((j,i)=>(i===q.current_job&&q.kind.includes('running')?'NOW: ':'')+'Round '+j.round+' | '+(j.opponent==='d1'?'D1':'historical best')+' | '+j.games.toLocaleString()+' games per seat'+(j.seconds?' | '+Math.round(j.seconds/60)+' min budget':'')).join('\n')}
let data={},revision=0;setInterval(showQueue,1000);const fmt=x=>x==null?'—':Number(x).toFixed(3);function interval(x,ci){return x==null?'—':fmt(x)+'%'+(ci?' ['+ci.map(fmt).join(', ')+']':'')}
function xpos(r){let mode=document.getElementById('axis').value;return mode==='round'?r.round:mode==='targets'?(data.training||[]).find(z=>z.round===r.round)?.cumulative_targets:r.training_seconds/3600}
function layout(title){return {paper_bgcolor:'#19243a',plot_bgcolor:'#19243a',font:{color:'#e2e8f0'},margin:{t:20,r:25,b:60,l:75},uirevision:revision,xaxis:{title:document.getElementById('axis').selectedOptions[0].text,type:document.getElementById('logx').checked?'log':'linear',gridcolor:'#334155',minor:{showgrid:true,gridcolor:'#25334a'},exponentformat:'power'},yaxis:{title,gridcolor:'#334155',minor:{showgrid:true,gridcolor:'#25334a'},ticksuffix:title.includes('%')?'%':''},legend:{orientation:'h'}}}
function draw(){let es=data.evaluations||[],train=data.training||[];let labels=[...new Set(es.map(e=>e.label))];let traces=labels.map(label=>{let a=es.filter(e=>e.label===label&&e.gap_percent!=null);return {name:label,x:a.map(xpos),y:a.map(e=>e.gap_percent),mode:'lines+markers',error_y:{type:'data',symmetric:false,array:a.map(e=>e.gap_ci95[1]-e.gap_percent),arrayminus:a.map(e=>e.gap_percent-e.gap_ci95[0]),visible:true}}});Plotly.react('gap',traces,layout('Measured gap (%)'),{responsive:true,scrollZoom:true});
let wes=es.filter(e=>e.label.startsWith('corrected_'));if(!wes.length)wes=es;let opponents=[...new Set(wes.map(e=>e.opponent||'d1'))];Plotly.react('wins',opponents.flatMap(op=>[0,1].map(s=>{let a=wes.filter(e=>(e.opponent||'d1')===op&&e.seats?.[s]).sort((a,b)=>a.round-b.round);return {name:'P'+(s+1)+' vs '+(op==='d1'?'D1':'historical policy'),x:a.map(xpos),y:a.map(e=>e.seats[s].win_percent),mode:'lines+markers',text:a.map(e=>e.label),error_y:{type:'data',symmetric:false,array:a.map(e=>e.seats[s].ci95[1]-e.seats[s].win_percent),arrayminus:a.map(e=>e.seats[s].win_percent-e.seats[s].ci95[0]),visible:true}}})),layout('Win rate (%)'),{responsive:true,scrollZoom:true});
Plotly.react('loss',['all','early','middle','late'].map(k=>({name:k,x:train.map(xpos),y:train.map(r=>r.fit.rmse[k]),mode:'lines+markers'})),layout('Held-out target RMSE'),{responsive:true,scrollZoom:true});
document.getElementById('rows').innerHTML=es.slice().reverse().map(e=>'<tr><td>'+e.round+' / '+e.label+'</td><td>'+e.updates+'</td><td>'+e.particles+'</td><td>'+e.seats.map(s=>s?.games||0).join(' / ')+'</td>'+e.seats.map(s=>'<td>'+(s?interval(s.win_percent,s.ci95):'Incomplete')+'</td>').join('')+'<td>'+interval(e.gap_percent,e.gap_ci95)+'</td></tr>').join('')}
async function refresh(){try{let r=await fetch('/data',{cache:'no-store'});data=await r.json();let s=data.status||{},a=data.active||s;document.getElementById('state').textContent=(s.kind||'Waiting')+' · last event '+(s.utc||'');document.getElementById('cards').innerHTML='<div><b>'+a.round+'</b>round</div><div><b>'+fmt((a.training_seconds||0)/3600)+'</b>training hours</div><div><b>'+(a.targets||0).toLocaleString()+'</b>PBS targets</div>';document.getElementById('detail').textContent=JSON.stringify(s,null,2);document.getElementById('events').textContent=(data.events||[]).map(e=>JSON.stringify(e)).join('\n');draw()}catch(e){document.getElementById('state').textContent='Refresh failed: '+e}}
function resetZoom(){revision++;draw()}document.getElementById('axis').onchange=resetZoom;document.getElementById('logx').onchange=resetZoom;refresh();setInterval(refresh,5000);
</script></body></html>'''

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs30_20261104/main');p.add_argument('--port',type=int,default=18808);a=p.parse_args();folder=Path(a.out)
    from plotly.offline import get_plotlyjs
    js=get_plotlyjs().encode()
    def read(name,default):
        try:return json.loads((folder/name).read_text())
        except (OSError,ValueError):return default
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/plotly.js':body=js;kind='application/javascript'
            elif self.path=='/data':
                result=read('summary.json',{});result['status']=read('status.json',{});result['queue']=read('precision_queue.json',{})
                try:
                    with (folder/'events.jsonl').open('rb') as f:f.seek(max(0,(folder/'events.jsonl').stat().st_size-10000));lines=f.read().decode().splitlines()
                    result['events']=[json.loads(line) for line in lines[1:][-12:]]
                except (OSError,ValueError):pass
                body=json.dumps(transform_result(result,folder)).encode();kind='application/json'
            else:body=HTML.encode();kind='text/html; charset=utf-8'
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()

if __name__=='__main__':main()
