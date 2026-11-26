"""Read-only progress and results for the finite CALL-teacher study."""
import argparse,json,time
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from plotly.offline import get_plotlyjs

PAGE='''<!doctype html><html><head><meta charset="utf-8"><title>5v5 CALL-teacher study</title>
<style>body{font:16px system-ui;color:#e9f0f8;background:#101923;max-width:1250px;margin:24px auto;padding:0 20px}h1{font-size:28px}p{line-height:1.6}.card{background:#192634;border:1px solid #354859;border-radius:12px;padding:20px;margin:16px 0}.muted{color:#b0c2d3}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:10px;text-align:left;border-bottom:1px solid #354859}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.plot{height:350px}pre{white-space:pre-wrap;font-size:13px}a{color:#8de8d4}@media(max-width:800px){.grid{display:block}}</style>
<script src="/plotly.js"></script></head><body><h1>5v5 · CALL-teacher research</h1>
<p class="muted">Diagnose continuation assumptions → stronger frontier labels → short learning sequence. GPU B · RTX 5090.</p>
<div class="card"><h2 id="stage">Loading</h2><p id="detail"></p><p id="fresh" class="muted"></p></div>
<div class="card"><h2>Policy scores against hybrid152k</h2><p>Each percentage is the research policy's win rate from that seat. Error bars are 95% public-trajectory intervals with exact hand integration and independent action controls. This is not exploitability.</p><table><thead><tr><th>Policy</th><th>P1 wins [95% CI]</th><th>P2 wins [95% CI]</th><th>Trajectories / seat</th></tr></thead><tbody id="scores"></tbody></table></div>
<div class="grid"><div id="p1" class="plot"></div><div id="p2" class="plot"></div></div>
<div class="grid"><div id="actions" class="plot"></div><div id="gap" class="plot"></div></div>
<div class="card"><h2>What the diagnostics mean</h2><p><b>Action substitution loss:</b> replace the first decision in the deeper CALL reference game, holding its later play fixed. Smaller is better in that reference game; this is not a whole-game score.</p><p><b>Explicit half-game gap:</b> ordinary CFR+ solves the same game that the half-mixture leaf function describes. Comparing its restricted-game gap with the leaf implementation checks solver behaviour separately from whether the continuation assumption is useful.</p><p><b>Teacher allocation:</b> 65% of work for nonterminal ply-four queries, 25% later nonterminal, 10% terminal. Training uses independently computed deeper CALL targets; hybrid152k is evaluation only.</p><pre id="coverage"></pre></div>
<script>
const $=id=>document.getElementById(id),cfg={responsive:true,scrollZoom:true,displaylogo:false};
function layout(title,x,y){return {title:{text:title,font:{size:17}},font:{color:'#e9f0f8'},paper_bgcolor:'#101923',plot_bgcolor:'#101923',margin:{l:75,r:15,t:50,b:65},uirevision:'stable',hovermode:'closest',xaxis:{title:{text:x},gridcolor:'#354859',minor:{showgrid:true,gridcolor:'#233341'},tickformat:'~g'},yaxis:{title:{text:y},gridcolor:'#354859',minor:{showgrid:true,gridcolor:'#233341'},tickformat:'.3~f'},legend:{orientation:'h'}}}
const fmt=x=>Number(x).toFixed(3),interval=(v,ci)=>fmt(v)+'% ['+ci.map(fmt).join(', ')+']';
async function refresh(){try{let r=await fetch('/api/state',{cache:'no-store'}),d=await r.json(),q=d.queue||{},s=d.active||{};
$('stage').textContent=(d.stage||'Preparing').replaceAll('_',' ');let parts=[(s.kind||'').replaceAll('_',' ')];if(s.last!=null)parts.push('latest claim '+(s.last+1));if(s.update)parts.push(s.update+' / '+s.updates+' CFR updates');if(s.completed_groups)parts.push(s.completed_groups+' public groups checked');if(s.collecting_round)parts.push('round '+s.collecting_round);if(s.step)parts.push('fit update '+s.step+' / '+s.total);if(s.completed!=null)parts.push(s.total!=null?s.completed+' / '+s.total+' trajectories complete':s.completed+' labelled positions in this allocation');if(s.groups!=null)parts.push(s.groups+' / '+s.available_groups+' public groups covered');if(s.mode)parts.push(s.mode);if(s.gap_percent!=null)parts.push('restricted gap '+fmt(s.gap_percent)+'%');if(s.error)parts.push(s.error);$('detail').textContent=parts.join(' · ');$('fresh').textContent=(s.utc?'Last worker event '+Math.round(d.now-Date.parse(s.utc)/1000)+' seconds ago · ':'')+'Fetched '+new Date().toLocaleTimeString();
let evals=d.learning?.evaluations||[],rows=[{name:'Four-ply CALL reference (different horizon)',v:{per_seat:[49.23574,49.43928],seat_ci95:[[48.92329,49.54820],[48.99357,49.88499]],trajectories_per_seat:256}},{name:'Half mixture, old modified CFR-AVG',v:{per_seat:[49.050,39.538],seat_ci95:[[48.505,49.594],[38.541,40.535]],trajectories_per_seat:128}}];
for(let e of evals)rows.push({name:'CALL-teacher round '+e.round,v:e.unit_4096});let ep=d.evaluation;if(ep&&!evals.some(e=>e.round===ep.round))rows.push({name:'Round '+ep.round+' (partial)',v:ep.unit_4096});if(d.half_evaluation?.unit_4096)rows.push({name:'Half mixture, exact reweighting'+(d.half_evaluation.complete?'':' (partial)'),v:d.half_evaluation.unit_4096});
$('scores').innerHTML=rows.map(r=>'<tr><td>'+r.name+'</td>'+r.v.per_seat.map((v,s)=>'<td>'+interval(v,r.v.seat_ci95[s])+'</td>').join('')+'<td>'+r.v.trajectories_per_seat+'</td></tr>').join('');
for(let s=0;s<2;s++){let l=layout('P'+(s+1)+' wins against hybrid152k','Win rate (%)','');l.margin.l=165;l.yaxis.type='category';l.yaxis.tickformat=null;l.shapes=[{type:'line',yref:'paper',y0:0,y1:1,x0:50,x1:50,line:{color:'#8998a6',dash:'dot'}}];Plotly.react('p'+(s+1),[{x:rows.map(r=>r.v.per_seat[s]),y:rows.map(r=>r.name.includes('CALL reference')?'Four-ply CALL':r.name.includes('old modified')?'Half / old shortcut':r.name.includes('exact reweighting')?'Half / exact reweighting':r.name),mode:'markers',marker:{size:10},error_x:{type:'data',symmetric:false,array:rows.map(r=>r.v.seat_ci95[s][1]-r.v.per_seat[s]),arrayminus:rows.map(r=>r.v.per_seat[s]-r.v.seat_ci95[s][0])}}],l,cfg);}
let groups=d.diagnosis||[];Plotly.react('actions',['call','half'].map(name=>({name:name==='call'?'CALL leaves':'Half leaves',x:groups.filter(g=>!g.mirror).map(g=>g.last+1),y:groups.filter(g=>!g.mirror).map(g=>g.metrics[name].substitution_loss_pp.reduce((a,b)=>a+b,0)/g.rows),mode:'lines+markers'})),layout('Root decisions scored in a deeper CALL game','Latest claim (1-based)','Substitution loss (percentage points)'),cfg);
let ex=d.explicit||[],budgets=[128,512,2048];let l=layout('Restricted profile gaps (suffix re-solved)','CFR updates','Restricted-game gap (%)');l.xaxis.type='log';l.xaxis.tickmode='array';l.xaxis.tickvals=budgets;l.xaxis.ticktext=['128','512','2,048'];l.yaxis.type='log';let or=d.oracle||[],traces=[];
if(or.length){let modes=['explicit','modified','current','average_exact'];let keys=[...new Set(or.map(r=>r.last+':'+r.actor))].filter(k=>modes.every(m=>budgets.every(u=>or.some(r=>r.last+':'+r.actor===k&&r.mode===m&&r.updates===u))));traces=modes.map(m=>({name:m.replaceAll('_',' '),x:budgets,y:budgets.map(u=>{let v=or.filter(r=>r.mode===m&&r.updates===u&&keys.includes(r.last+':'+r.actor));return v.length?v.reduce((a,b)=>a+b.gap_percent,0)/v.length:null}),mode:'lines+markers'}));}
else traces=['leaf_solver_gap','explicit_gap'].map(k=>({name:k==='leaf_solver_gap'?'Half-leaf CFR-AVG':'Explicit CFR+',x:budgets,y:budgets.map(u=>{let v=ex.filter(e=>e.updates===u&&e.last===6);return v.length?v.reduce((a,b)=>a+b[k],0)/v.length:null}),mode:'lines+markers'}));Plotly.react('gap',traces,l,cfg);
$('coverage').textContent=JSON.stringify(d.preparation||d.teacher||{},null,2);
}catch(e){$('stage').textContent='Connection error';$('detail').textContent=String(e);}}
refresh();setInterval(refresh,10000);
</script></body></html>'''


def main(a):
    root=Path(a.out);js=get_plotlyjs().encode()
    def read(p):
        try:return json.loads(p.read_text())
        except (OSError,ValueError):return {}
    def state():
        queue=read(root/'queue.json');stage=queue.get('stage','diagnosis')
        learner=read(root/'learning/status.json');learning=read(root/'learning/summary.json')
        if learner:stage='learning';active=learner
        else:active=read(root/stage/'status.json')
        if queue.get('kind')=='ready_for_learning_review' and not learner:stage='diagnostics complete; reviewing learning gate'
        diagnosis=read(root/'diagnosis/results.json');explicit=read(root/'explicit_half/results.json');prep=read(root/'preparation/results.json')
        oracle=read(root/'oracle_modes/results.json')
        return dict(now=time.time(),stage=stage,active=active,queue=queue,diagnosis=diagnosis.get('groups',[]),
            explicit=explicit.get('rows',[]),preparation=dict(gate=prep.get('gate'),label_stats=prep.get('label_stats')) if prep else {},
            oracle=oracle.get('rows',[]),learning=learning,evaluation=read(root/'learning/evaluation_progress.json'),
            half_evaluation=read(root/'half_exact_eval/results.json') or read(root/'half_exact_eval/assessment.json'))
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path=self.path.split('?')[0]
            if path=='/plotly.js':body=js;kind='application/javascript'
            elif path=='/api/state':body=json.dumps(state()).encode();kind='application/json'
            else:body=PAGE.encode();kind='text/html; charset=utf-8'
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store' if path!='/plotly.js' else 'max-age=86400');self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('0.0.0.0',a.port),Handler).serve_forever()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_call_teacher_20261115');p.add_argument('--port',type=int,default=18810);main(p.parse_args())
