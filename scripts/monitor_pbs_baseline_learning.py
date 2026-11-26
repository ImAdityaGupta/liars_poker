"""Small read-only dashboard for deterministic study and residual learner."""
import argparse,json,time,sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from plotly.offline import get_plotlyjs

PAGE=r'''<!doctype html><html><head><meta charset="utf-8"><title>5v5 · Baseline search and learning</title>
<style>body{font:16px system-ui;background:#101720;color:#e5edf6;max-width:1250px;margin:28px auto;padding:0 20px}h1{font-size:28px}h2{font-size:21px}p{line-height:1.6}.muted{color:#a5b6c8}.card{padding:20px;background:#182331;border:1px solid #304153;border-radius:12px;margin:18px 0}.plots{display:grid;grid-template-columns:1fr 1fr;gap:14px}.plot{height:360px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:10px;border-bottom:1px solid #304153}pre{white-space:pre-wrap;font-size:13px}.tag{color:#72e4c4}select{background:#182331;color:white;padding:6px}a{color:#72e4c4}@media(max-width:800px){.plots{display:block}}</style>
<script src="/plotly.js"></script></head><body><h1>5v5 · Baseline search and residual learning</h1>
<p class="muted">Six ranks, 69 claims · RTX 5090 · hybrid152k is the evaluation opponent only. Win rates are not exploitability.</p>
<div class="card"><h2 id="stage">Loading…</h2><p id="status"></p><p id="fresh" class="muted"></p><p id="totals"></p></div>
<div class="card" id="followupCard" style="display:none"><h2>Matched correction and teacher-coverage diagnostic</h2><p id="followupStatus"></p><table><thead><tr><th>Matched policy</th><th>P1 wins [95% CI]</th><th>P2 wins [95% CI]</th></tr></thead><tbody id="followupScores"></tbody></table><p class="muted">Same search schedule for both arms. The previous learner is paused. Partial scores are provisional.</p><pre id="followupTeachers"></pre></div>
<div class="card"><h2>Individual seat scores against hybrid152k</h2><p class="muted">All percentages count this search policy's wins. Error bars are 95% intervals across independent public trajectories; compatible hands are integrated exactly.</p>
<table><thead><tr><th>Policy</th><th>P1 wins [95% CI]</th><th>P2 wins [95% CI]</th><th>Trajectories / seat</th></tr></thead><tbody id="scores"></tbody></table></div>
<label>X axis <select id="axis"><option value="hours">Cumulative training hours</option><option value="targets">Cumulative labelled PBSs</option><option value="round">Completed round</option></select></label>
<div class="plots"><div id="p1" class="plot"></div><div id="p2" class="plot"></div></div>
<div class="plots"><div id="rmse" class="plot"></div><div id="coverage" class="plot"></div></div>
<div class="card"><h2>Recipe and provenance</h2><p>Search: fresh half-mixture baseline + learned correction; four-ply opening; stronger query teachers; complete small tails. Query supervision protects the opening frontier. A larger RMSE reduction does not establish stronger play.</p><pre id="recipe"></pre></div>
<script>
const $=id=>document.getElementById(id),fmt=(x,n=2)=>Number(x).toFixed(n);let data;
function layout(title,xlabel,ylabel){return {title:{text:title,font:{size:17}},paper_bgcolor:'#101720',plot_bgcolor:'#101720',font:{color:'#e5edf6'},margin:{l:68,r:15,t:50,b:60},uirevision:$('axis').value,xaxis:{title:{text:xlabel},gridcolor:'#344354',minor:{showgrid:true,gridcolor:'#233140'},tickformat:'~g'},yaxis:{title:{text:ylabel},gridcolor:'#344354',minor:{showgrid:true,gridcolor:'#233140'},tickformat:'.3~f'},legend:{orientation:'h'},hovermode:'closest'};}
const opts={responsive:true,scrollZoom:true,displaylogo:false};
function score(e){return e.unit_4096||e.primary_calibrated_4096;}
function interval(x,ci){return fmt(x,3)+'% ['+ci.map(v=>fmt(v,3)).join(', ')+']';}
function draw(){let s=data.learner_status||{},q=data.supervisor||{},study=data.study_status||{},sum=data.summary||{},training=sum.training||[],evals=sum.evaluations||[];
 let phase=q.kind||study.kind||s.kind||'Preparing';let st=s;
 if(phase==='waiting_for_deterministic_evaluation'||!q.kind)st=study;
 if(phase==='gpu_smoke')st=data.smoke_status||{};
 $('stage').textContent=phase.replaceAll('_',' ')+(st.kind?' · '+st.kind.replaceAll('_',' '):'');
 let parts=[];if(st.update)parts.push(st.update+' / '+st.updates+' CFR+ updates');if(st.last!=null)parts.push('Latest claim '+(st.last+1));if(st.completed!=null)parts.push(st.completed+' / '+st.total+' trajectories completed');if(st.step)parts.push('Fit '+st.step+' / '+st.total);if(st.collecting_round)parts.push('Learning round '+st.collecting_round);if(st.error)parts.push(st.error);
 $('status').textContent=parts.join(' · ');
 const age=st.utc?Math.max(0,(data.now-Date.parse(st.utc)/1000)):null;$('fresh').textContent=(age==null?'Waiting for first worker event':'Last worker event '+fmt(age,0)+' seconds ago')+' · fetched '+new Date().toLocaleTimeString();
 let a=sum.active||{};$('totals').textContent=(a.round||0)+' completed rounds · '+(a.targets||0).toLocaleString()+' labelled PBSs · '+fmt((a.training_seconds||0)/3600)+' training hours · '+fmt(100*(a.evaluation_seconds||0)/Math.max(1,(a.training_seconds||0)+(a.evaluation_seconds||0)),1)+'% time evaluating';
 let rows=[{name:'Four-ply CALL reference',v:{per_seat:[49.23574,49.43928],seat_ci95:[[48.92329,49.54820],[48.99357,49.88499]],trajectories_per_seat:256}}];
 if(data.study_result)rows.push({name:'Adaptive CALL + opening extensions',v:score(data.study_result)});
 else if(data.study_partial){let v=data.study_partial;rows.push({name:'Adaptive CALL — partial',v});}
 for(const e of evals)rows.push({name:'Half correction · round '+e.round,v:score(e)});
 $('scores').innerHTML=rows.map(r=>'<tr><td>'+r.name+'</td>'+r.v.per_seat.map((v,i)=>'<td>'+interval(v,r.v.seat_ci95[i])+'</td>').join('')+'<td>'+r.v.trajectories_per_seat+'</td></tr>').join('');
 const axis=$('axis').value,getx=e=>axis==='hours'?e.training_seconds/3600:axis==='targets'?e.cumulative_targets:e.round,xlabel=axis==='hours'?'Cumulative training time (hours)':axis==='targets'?'Cumulative labelled PBSs':'Completed learning round';
 for(let seat=0;seat<2;seat++){let l=layout('P'+(seat+1)+' win rate',xlabel,'Win rate against hybrid152k (%)');l.shapes=[{type:'line',xref:'paper',x0:0,x1:1,y0:50,y1:50,line:{color:'#6c7d90',dash:'dot'}}];Plotly.react('p'+(seat+1),[{x:evals.map(getx),y:evals.map(e=>score(e).per_seat[seat]),text:evals.map(e=>'Round '+e.round),mode:'lines+markers',line:{color:seat?'#88aaff':'#72e4c4'},error_y:{type:'data',symmetric:false,array:evals.map(e=>score(e).seat_ci95[seat][1]-score(e).per_seat[seat]),arrayminus:evals.map(e=>score(e).per_seat[seat]-score(e).seat_ci95[seat][0])}}],l,opts);}
 Plotly.react('rmse',[{x:training.map(getx),y:training.map(e=>e.fit.rmse.all),mode:'lines+markers',name:'Protected held-out mix',line:{color:'#f3bd72'}}],layout('Value fitting',xlabel,'Weighted RMSE against search targets'),opts);
 Plotly.react('coverage',[{x:training.map(e=>e.round),y:training.map(e=>e.teacher.rows),type:'bar',name:'Fresh query labels',marker:{color:'#88aaff'}},{x:training.map(e=>e.round),y:training.map(e=>e.capture.rows),type:'scatter',mode:'lines+markers',name:'Captured queries',line:{color:'#72e4c4'}}],layout('Actual search-frontier data','Learning round','PBS count'),opts);
 $('recipe').textContent=JSON.stringify(sum.config||data.config||{},null,2);
 const fs=data.followup_status,fr=data.followup_results||{},fp=data.followup_progress;
 if(fs){$('followupCard').style.display='block';let info=(fs.kind||'pending').replaceAll('_',' ');if(fs.arm)info+=' · '+fs.arm;if(fs.update)info+=' · update '+fs.update+'/'+fs.updates;if(fs.last!=null)info+=' · latest claim '+(fs.last+1);$('followupStatus').textContent=info;$('stage').textContent='Follow-up · '+info;$('status').textContent='Old learner paused; finite matched evaluation and query-sampler comparison.';const fage=fs.utc?Math.max(0,data.now-Date.parse(fs.utc)/1000):null;$('fresh').textContent=(fage==null?'':'Last diagnostic event '+fmt(fage,0)+' seconds ago · ')+'fetched '+new Date().toLocaleTimeString();let entries=Object.entries(fr.evaluations||{});if(fp&&!entries.some(([n])=>n===fp.arm))entries.push([fp.arm+' (partial)',fp]);$('followupScores').innerHTML=entries.map(([n,e])=>{let v=score(e);return '<tr><td>'+n+'</td>'+v.per_seat.map((x,i)=>'<td>'+interval(x,v.seat_ci95[i])+'</td>').join('')+'</tr>';}).join('');$('followupTeachers').textContent=Object.entries(fr.samplers||{}).map(([n,v])=>{let o=v.coverage.strata[0];return n+': '+v.coverage.rows+' labels; opening '+o.rows+' rows / '+o.histories+' histories / '+o.keys+' groups; '+fmt(v.stats.seconds,1)+' seconds';}).join('\n');}
}
async function refresh(){try{const r=await fetch('/api/state',{cache:'no-store'});data=await r.json();draw();}catch(e){$('stage').textContent='Dashboard connection error';$('status').textContent=String(e);}}$('axis').onchange=()=>draw();refresh();setInterval(refresh,10000);
</script></body></html>'''


def main(a):
    out=Path(a.out);study=Path(a.study);js=get_plotlyjs().encode()
    def read(p):
        try:return json.loads(p.read_text())
        except (OSError,ValueError):return None
    def state():
        result=dict(now=time.time(),summary=read(out/'summary.json'),config=read(out/'config.json'),
            learner_status=read(out/'status.json'),supervisor=read(out/'supervisor.json'),smoke_status=read(out/'smoke/status.json'),
            study_status=read(study/'status.json'),study_result=read(study/'results.json'),
            followup_status=read(Path('artifacts/pbs_half_followup_20261115/status.json')),
            followup_results=read(Path('artifacts/pbs_half_followup_20261115/results.json')),
            followup_progress=read(Path('artifacts/pbs_half_followup_20261115/evaluation_progress.json')))
        partial=read(study/'partial_confirmation.json');co=read(study/'coefficients.json')
        if partial and co:
            import numpy as np
            from scripts.run_pbs_call_depth_eval import summary
            result['study_partial']=summary(np.asarray(partial['scores'])+np.asarray(co['coefficients'])[:,None]*np.asarray(partial['controls'])[:,:,-1])
        return result
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith('/api/state'):payload=json.dumps(state()).encode();kind='application/json'
            elif self.path=='/plotly.js':payload=js;kind='text/javascript'
            else:payload=PAGE.encode();kind='text/html; charset=utf-8'
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(payload)))
            self.send_header('Cache-Control','public, max-age=86400' if self.path=='/plotly.js' else 'no-store');self.end_headers();self.wfile.write(payload)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('0.0.0.0',a.port),Handler).serve_forever()


if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_half_learning_20261115')
    p.add_argument('--study',default='artifacts/pbs_baseline_search_20261115');p.add_argument('--port',type=int,default=18810)
    main(p.parse_args())
