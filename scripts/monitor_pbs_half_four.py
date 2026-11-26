"""Read-only dashboard for the finite corrected four-ply comparison."""
import json,time
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from plotly.offline import get_plotlyjs

ROOT=Path('artifacts/pbs_half_four_20261116')
PAGE='''<!doctype html><meta charset="utf-8"><title>Four-ply half-mixture blocks</title>
<style>body{font:16px system-ui;background:#101923;color:#e9f0f8;max-width:1200px;margin:24px auto;padding:0 20px}h1{font-size:28px}.card{background:#192634;border:1px solid #354859;border-radius:12px;padding:20px;margin:16px 0}p{line-height:1.6}.muted{color:#b0c2d3}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:10px;border-bottom:1px solid #354859;text-align:left}.plots{display:grid;grid-template-columns:1fr 1fr}.plot{height:340px}pre{white-space:pre-wrap}@media(max-width:800px){.plots{display:block}}</style>
<script src="/plotly.js"></script><h1>Four-ply half-mixture blocks</h1>
<p>Corrected exact leaf reweighting · 512 CFR updates · whole-block play · no network or learning.</p>
<div class="card"><h2 id="stage">Loading</h2><p id="overall"></p><p id="detail"></p><p id="fresh" class="muted"></p></div>
<div class="card"><h2>Wins against hybrid152k</h2><p>Each column is the research policy's win rate from that seat. 95% intervals use independent public trajectories, exact hand integration and action controls. These are not exploitability estimates.</p><table><thead><tr><th>Policy</th><th>P1 wins [95% CI]</th><th>P2 wins [95% CI]</th><th>Trajectories / seat</th></tr></thead><tbody id="scores"></tbody></table></div>
<div class="plots"><div id="p1" class="plot"></div><div id="p2" class="plot"></div></div>
<div class="card"><h2>D1 response-service work</h2><p id="d1stage">No D1 benchmark yet.</p><pre id="d1detail"></pre><p class="muted">Correctness and construction timings; these are not exploitability scores.</p></div>
<div class="card"><h2>Batch sweep and measured costs</h2><p id="timing"></p><table><thead><tr><th>Latest claim</th><th>Batch</th><th>Setup seconds</th><th>PBS-updates / second</th><th>Peak GiB</th></tr></thead><tbody id="batches"></tbody></table><h3>Complete 512-update solves</h3><pre id="full"></pre></div>
<div class="card"><h2>Policy contract</h2><p>Four plies at every nonterminal block; complete search with at most 12 raises left. A single sampled iterate and its matching belief policy are retained through the block. No resolving at the second decision. The saved reference differs only by using two-ply early/middle blocks.</p><p>Benchmark PBSs and computed values, plus encountered evaluation PBSs, are retained. They are not automatically used as neural training targets.</p></div>
<script>
const $=id=>document.getElementById(id),fmt=x=>Number(x).toFixed(3),cfg={responsive:true,scrollZoom:true,displaylogo:false};
async function refresh(){try{let r=await fetch('/api/state',{cache:'no-store'}),d=await r.json(),s=d.status||{};
$('stage').textContent=(s.kind||'Preparing').replaceAll('_',' ');let parts=[];
if(s.last!=null)parts.push('Latest claim '+(s.last+1));if(s.batch)parts.push('Batch '+s.batch);if(s.update)parts.push(s.update+' / '+s.updates+' CFR updates');if(s.completed!=null)parts.push(s.completed+' / '+s.total+' trajectories complete');if(s.queries)parts.push(s.queries+' PBSs in current group');if(s.error)parts.push(s.error);
$('detail').textContent=parts.join(' · ');$('fresh').textContent=(s.utc?'Last event '+Math.round(d.now-Date.parse(s.utc)/1000)+' seconds ago · ':'')+'Fetched '+new Date().toLocaleTimeString();
let q=d.d1||{};$('d1stage').textContent=(q.kind||'Not started').replaceAll('_',' ');$('d1detail').textContent=Object.entries(q).filter(([k])=>k!='kind').map(([k,v])=>k.replaceAll('_',' ')+': '+(typeof v==='object'?JSON.stringify(v):v)).join(String.fromCharCode(10));
let scored=d.result?.unit_4096?.trajectories_per_seat||0;$('overall').textContent=scored+' / 64 public trajectories per seat fully scored'+(d.result?.complete?' — complete':'. Scores update after each group of 16 per seat; current solve progress is below.');
let rows=[{name:'Two-ply middle (reference)',v:{per_seat:[50.674426669,50.403892539],seat_ci95:[[49.911143481,51.437709857],[49.747857457,51.059927621]],trajectories_per_seat:64}}];
if(d.result?.unit_4096)rows.push({name:'Four-ply blocks'+(d.result.complete?'':' (partial)'),v:d.result.unit_4096});
$('scores').innerHTML=rows.map(r=>'<tr><td>'+r.name+'</td>'+r.v.per_seat.map((v,s)=>'<td>'+fmt(v)+'% ['+r.v.seat_ci95[s].map(fmt).join(', ')+']</td>').join('')+'<td>'+r.v.trajectories_per_seat+'</td></tr>').join('');
for(let seat=0;seat<2;seat++){let l={title:'P'+(seat+1)+' win rate',paper_bgcolor:'#101923',plot_bgcolor:'#101923',font:{color:'#e9f0f8'},margin:{l:175,r:20,t:55,b:55},uirevision:'fixed',xaxis:{title:'Win rate (%)',gridcolor:'#354859',minor:{showgrid:true,gridcolor:'#233341'},tickformat:'.2f'},yaxis:{type:'category'},shapes:[{type:'line',x0:50,x1:50,yref:'paper',y0:0,y1:1,line:{color:'#8998a6',dash:'dot'}}]};Plotly.react('p'+(seat+1),[{x:rows.map(r=>r.v.per_seat[seat]),y:rows.map(r=>r.name),mode:'markers',marker:{size:10},error_x:{type:'data',symmetric:false,array:rows.map(r=>r.v.seat_ci95[seat][1]-r.v.per_seat[seat]),arrayminus:rows.map(r=>r.v.per_seat[seat]-r.v.seat_ci95[seat][0])}}],l,cfg);}
let b=d.benchmark||{};$('batches').innerHTML=(b.rows||[]).map(r=>'<tr><td>'+(r.last+1)+'</td><td>'+r.batch+'</td><td>'+(r.oom?'OOM':fmt(r.setup_seconds))+'</td><td>'+(r.oom?'—':fmt(r.pbs_updates_per_second))+'</td><td>'+(r.oom?'—':fmt(r.peak_gib))+'</td></tr>').join('');$('full').textContent=(b.full||[]).map(r=>'Claim '+(r.last+1)+', P'+(r.actor+1)+': '+fmt(r.setup_seconds)+'s setup + '+fmt(r.seconds)+'s solve').join(String.fromCharCode(10));$('timing').textContent=b.complete?'Sweep complete. Actual group size may be smaller than the selected batch cap.':'Timing the actual GPU path before evaluation.';
}catch(e){$('stage').textContent='Connection error';$('detail').textContent=String(e);}}
refresh();setInterval(refresh,10000);
</script>'''


def main():
    js=get_plotlyjs().encode()
    def read(name):
        try:return json.loads((ROOT/name).read_text())
        except (OSError,ValueError):return {}
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path=self.path.split('?')[0]
            if path=='/api/state':body=json.dumps(dict(now=time.time(),status=read('status.json'),benchmark=read('benchmark.json'),result=read('results.json') or read('assessment.json'),d1=read('../pbs_block_d1_20261116/status.json'))).encode();kind='application/json'
            elif path=='/plotly.js':body=js;kind='application/javascript'
            else:body=PAGE.encode();kind='text/html; charset=utf-8'
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store' if path!='/plotly.js' else 'max-age=86400');self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('0.0.0.0',18810),Handler).serve_forever()


if __name__=='__main__':main()
