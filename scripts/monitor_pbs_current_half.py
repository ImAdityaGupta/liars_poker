"""Read-only overnight learner and controlled-D1 dashboard."""
import json,time
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from plotly.offline import get_plotlyjs
OUT=Path('artifacts/pbs_current_half_20261116');PILOT=Path('artifacts/pbs_block_d1_pilot_20261116')
PAGE=r'''<!doctype html><meta charset="utf-8"><title>5v5 half-mixture correction</title>
<style>body{font:16px system-ui;background:#101923;color:#edf3fa;max-width:1250px;margin:24px auto;padding:0 20px}h1{font-size:27px}.card{background:#192634;border:1px solid #354859;border-radius:12px;padding:20px;margin:16px 0}p{line-height:1.6}.muted{color:#aebed0}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:9px;border-bottom:1px solid #354859;text-align:left}.plots{display:grid;grid-template-columns:1fr 1fr}.plot{height:370px}pre{white-space:pre-wrap;font-size:13px}select{padding:6px;background:#192634;color:white}@media(max-width:800px){.plots{display:block}}</style>
<script src="/plotly.js"></script><h1>5v5: half-mixture baseline + neural correction</h1>
<p class="muted">Current-belief value backups; whole-block play. Hybrid152k is an evaluation opponent only.</p>
<div class="card"><h2 id="stage">Loading</h2><p id="detail"></p><p id="fresh" class="muted"></p><p id="totals"></p></div>
<div class="card"><h2>Individual win rates against hybrid152k</h2><p>95% intervals across independent public trajectories, integrating compatible hands and using cheap rollout action controls. These are not exploitability scores. Round0 is this run's zero-correction baseline.</p><table><thead><tr><th>Round</th><th>P1 wins [95% CI]</th><th>P2 wins [95% CI]</th><th>Trajectories / seat</th></tr></thead><tbody id="scores"></tbody></table></div>
<label>X axis <select id="axis"><option value="hours">Training hours</option><option value="targets">Labelled PBSs</option><option value="round">Completed rounds</option></select></label>
<div class="plots"><div id="p1" class="plot"></div><div id="p2" class="plot"></div><div id="fit" class="plot"></div><div id="labels" class="plot"></div></div>
<div class="card"><h2>Bounded controlled D1 pilot</h2><p id="pilotstage"></p><pre id="pilot"></pre><p class="muted">Approximate hidden-state attacker. Tight scoring intervals do not measure attacker approximation error. An unfinished time-limited pilot has no fixed-N CI.</p></div>
<div class="card"><h2>Recipe and checks</h2><p>Cold zero correction; 4-ply opening, 2-ply middle, 4-ply late, terminal solves at12 remaining raises. No re-solving inside retained blocks. Protected actual-frontier labels and breadth across teacher keys. No modified-CFR-AVG temporal difference.</p><pre id="checks"></pre><details><summary>Full configuration</summary><pre id="config"></pre></details></div>
<script>
const $=x=>document.getElementById(x),fmt=x=>Number(x).toFixed(3),opts={responsive:true,scrollZoom:true,displaylogo:false};let state;
function layout(title,x,y){return {title:{text:title,font:{size:17}},paper_bgcolor:'#101923',plot_bgcolor:'#101923',font:{color:'#edf3fa'},margin:{l:72,r:20,t:55,b:65},uirevision:$('axis').value,xaxis:{title:{text:x},gridcolor:'#354859',minor:{showgrid:true,gridcolor:'#233341'},tickformat:'~g'},yaxis:{title:{text:y},gridcolor:'#354859',minor:{showgrid:true,gridcolor:'#233341'},tickformat:'.3~f'},legend:{orientation:'h'}};}
function draw(){const d=state,q=d.supervisor||{},s=q.kind==='waiting_for_d1_pilot'?(d.pilot_status||{}):q.kind==='gpu_smoke'?(d.smoke||{}):q.kind==='numerical_and_batch_gate'?(d.gate_progress||{}):(d.status||{}),sum=d.summary||{},a=sum.active||{},tr=sum.training||[],es=sum.evaluations||[];
 $('stage').textContent=(q.kind||'Preparing').replaceAll('_',' ')+' / '+(s.kind||'Waiting').replaceAll('_',' ');
 $('detail').textContent=Object.entries(s).filter(([k,v])=>['round','collecting_round','last','depth','batch','update','updates','step','total','completed','total_per_seat','seconds','error'].includes(k)).map(([k,v])=>k.replaceAll('_',' ')+': '+(typeof v==='number'?Number(v.toFixed(2)):v)).join(' | ');
 $('fresh').textContent=(s.utc?'Last worker event '+Math.round(d.now-Date.parse(s.utc)/1000)+' seconds ago. ':'')+'Fetched '+new Date().toLocaleTimeString();
 $('totals').textContent=(a.round||0)+' rounds; '+(a.targets||0).toLocaleString()+' labelled PBSs; '+((a.training_seconds||0)/3600).toFixed(2)+' training hours; '+(100*(a.evaluation_seconds||0)/Math.max(1,(a.training_seconds||0)+(a.evaluation_seconds||0))).toFixed(1)+'% evaluating.';
 let rows=es.map(e=>({name:e.round,v:e.unit_4096}));if(d.progress?.unit_4096&&!es.some(e=>e.round===d.progress.round))rows.push({name:d.progress.round+' (partial)',v:d.progress.unit_4096});
 $('scores').innerHTML=rows.map(r=>'<tr><td>'+r.name+'</td>'+r.v.per_seat.map((v,s)=>'<td>'+fmt(v)+'% ['+r.v.seat_ci95[s].map(fmt).join(', ')+']</td>').join('')+'<td>'+r.v.trajectories_per_seat+'</td></tr>').join('');
 const axis=$('axis').value,x=e=>axis==='hours'?e.training_seconds/3600:axis==='targets'?e.cumulative_targets:e.round,xlabel=axis==='hours'?'Training hours':axis==='targets'?'Cumulative labelled PBSs':'Completed round';
 for(let seat=0;seat<2;seat++){let l=layout('P'+(seat+1)+' wins',xlabel,'Win rate (%)');l.shapes=[{type:'line',xref:'paper',x0:0,x1:1,y0:50,y1:50,line:{color:'#708090',dash:'dot'}}];Plotly.react('p'+(seat+1),[{x:es.map(x),y:es.map(e=>e.unit_4096.per_seat[seat]),mode:'lines+markers',error_y:{type:'data',symmetric:false,array:es.map(e=>e.unit_4096.seat_ci95[seat][1]-e.unit_4096.per_seat[seat]),arrayminus:es.map(e=>e.unit_4096.per_seat[seat]-e.unit_4096.seat_ci95[seat][0])}}],l,opts);}
 Plotly.react('fit',[{x:tr.map(x),y:tr.map(e=>e.fit.initial_rmse.all),name:'Before fit',mode:'lines+markers'},{x:tr.map(x),y:tr.map(e=>e.fit.rmse.all),name:'After fit',mode:'lines+markers'}],layout('Held-out prediction error',xlabel,'Weighted RMSE'),opts);
 Plotly.react('labels',[{x:tr.map(e=>e.round),y:tr.map(e=>e.teacher.rows),type:'bar',name:'New query labels'},{x:tr.map(e=>e.round),y:tr.map(e=>e.replay_rows),mode:'lines+markers',name:'Replay rows'}],layout('Supervision and replay','Round','PBS count'),opts);
 $('pilotstage').textContent=(d.pilot_status?.kind||'Waiting').replaceAll('_',' ');$('pilot').textContent=JSON.stringify(d.pilot_result||d.pilot_partial||{},null,2);
 $('checks').textContent=JSON.stringify({gpu_smoke:d.smoke_pass,resume:d.resume_pass,numerical:d.numerical_gate,batches:d.batch_tuning?.chosen},null,2);$('config').textContent=JSON.stringify(sum.config||d.config||{},null,2);
}
async function refresh(){try{state=await (await fetch('/api/state',{cache:'no-store'})).json();draw();}catch(e){$('stage').textContent='Dashboard error';$('detail').textContent=String(e);}}
$('axis').onchange=()=>draw();refresh();setInterval(refresh,10000);
</script>'''

def main():
    js=get_plotlyjs().encode()
    def read(p):
        try:return json.loads(p.read_text())
        except (OSError,ValueError):return None
    def state():
        data={k:read(OUT/f) for k,f in dict(supervisor='supervisor.json',status='status.json',summary='summary.json',
            config='config.json',progress='evaluation_progress.json',smoke='smoke/status.json',smoke_pass='gpu_smoke_passed.json',
            resume_pass='resume_gate_passed.json',numerical_gate='numerical_gate.json',batch_tuning='batch_tuning.json',gate_progress='gate_progress.json').items()}
        data.update(now=time.time(),pilot_status=read(PILOT/'status.json'),pilot_result=read(PILOT/'results.json'),pilot_partial=read(PILOT/'partial.json'))
        return data
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path=self.path.split('?')[0]
            if path=='/api/state':data=json.dumps(state()).encode();kind='application/json'
            elif path=='/plotly.js':data=js;kind='application/javascript'
            else:data=PAGE.encode();kind='text/html; charset=utf-8'
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store' if path!='/plotly.js' else 'max-age=86400');self.end_headers();self.wfile.write(data)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('0.0.0.0',18810),Handler).serve_forever()

if __name__=='__main__':main()
