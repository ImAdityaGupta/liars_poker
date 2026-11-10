"""Read-only dashboard for the 12h self-play learning experiment."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import monitor_pbs30 as monitor

monitor.HTML=r'''<!doctype html><html><head><meta charset="utf-8"><title>5v5 PBS self-play learning</title>
<script src="/plotly.js"></script><style>
body{background:#101827;color:#e2e8f0;font:16px system-ui;margin:24px auto;max-width:1350px;padding:0 18px}h1{margin-bottom:8px}small{color:#acb9cc}section{background:#19243a;padding:18px;border-radius:12px;margin:16px 0}.cards{display:flex;gap:28px;flex-wrap:wrap}.cards b{display:block;font-size:25px}.plot{height:380px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;border-bottom:1px solid #334155;text-align:right}td:first-child,th:first-child{text-align:left}pre{white-space:pre-wrap;max-height:220px;overflow:auto}label{margin-right:20px}a{color:#7dd3fc}.good{color:#64dbb6}.warn{color:#fbbf24}
</style></head><body><h1>5v5 PBS: self-play learning</h1><small>Specialised two-action CFR+ · belief-weighted value fitting · deeper teacher targets · frozen 74k hybrid used only for evaluation</small>
<section><p id="state">Connecting…</p><p id="recipe"></p><div id="cards" class="cards"></div><pre id="stage"></pre></section>
<section id="refreshsection" hidden><h2>Round 49: less frequent neural refresh</h2>
<p id="refreshstate"></p><small>Frozen network and hybrid 74k. Alternating CFR+ and linear private-iterate sampling unchanged. Only neural predictions are cached: current reach weights, exact calls and zero-sum correction are recomputed. 512 paired trajectories per seat; refresh1 results reused.</small>
<div class="plot" id="refreshplot"></div><div style="overflow-x:auto"><table><thead><tr><th>Updates / refresh interval</th><th>Trajectories / seat</th><th>P1 win [95% CI]</th><th>P2 win [95% CI]</th><th>Balanced win [95% CI]</th><th>Minutes</th></tr></thead><tbody id="refreshrows"></tbody></table></div>
<h3>Paired change versus 4096 / refresh1</h3><small>Percentage points; only matching completed pools are compared. The optional longer-search follow-up is selected after the fixed-budget comparison and is exploratory.</small>
<table><thead><tr><th>Candidate</th><th>Paired trajectories / seat</th><th>P1 change [95% CI]</th><th>P2 change [95% CI]</th><th>Balanced change [95% CI]</th></tr></thead><tbody id="refreshpairs"></tbody></table><pre id="refreshplan"></pre></section>
<section id="budgetsection" hidden><h2>Round 49: search budget on the same network</h2>
<p id="budgetstate"></p><small id="budgetmethod">Frozen round 49 network vs frozen hybrid 74k. Depth two throughout; shared random streams; linear private-iterate sampling. Training stays paused.</small>
<div class="plot" id="budgetplot"></div><div style="overflow-x:auto"><table><thead><tr><th>CFR updates</th><th>Trajectories / seat</th><th>P1 win [95% CI]</th><th>P2 win [95% CI]</th><th>Balanced win [95% CI]</th><th>Minutes</th></tr></thead><tbody id="budgetrows"></tbody></table></div>
<h3>Paired changes</h3><small>Positive means the larger search budget wins more. All changes and intervals are in percentage points. During collection, comparisons use only pools completed for both budgets; counts are shown below.</small>
<table><thead><tr><th>Comparison</th><th>Paired trajectories / seat</th><th>P1 change [95% CI]</th><th>P2 change [95% CI]</th><th>Balanced change [95% CI]</th></tr></thead><tbody id="budgetpairs"></tbody></table></section>
<label>X axis <select id="axis"><option value="time">Training hours</option><option value="targets">Collected PBS targets</option><option value="round">Learning round</option></select></label><label><input id="logx" type="checkbox">Log x</label><button id="reset">Reset zoom</button>
<section><h2>Head-to-head performance</h2><small>Average of the two seat win rates. 50% means parity over both seats. These are fixed-opponent matches, not exploitability. Whiskers show 95% trajectory-sampling intervals.</small><div class="plot" id="balanced"></div><div class="plot" id="wins"></div></section>
<section><h2>Is the network learning?</h2><small>Validation uses own-hand posterior weights with 10% counterfactual coverage. Losses compare changing bootstrap targets; they are not a fixed test-set learning curve.</small><div class="plot" id="loss"></div><div class="plot" id="throughput"></div></section>
<section><h2>Evaluation results</h2><div style="overflow-x:auto"><table><thead><tr><th>Round / check</th><th>CFR updates</th><th>Trajectories / seat</th><th>P1 win [95% CI]</th><th>P2 win [95% CI]</th><th>Balanced win [95% CI]</th><th>Minutes</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<section id="learningpairssection" hidden><h2>Paired change from starting round 49</h2><small>Percentage points, with 95% intervals. Compares matching trajectory streams at 4096 updates / refresh4. Quick checks have fewer trajectories than the final check.</small><table><thead><tr><th>Round / check</th><th>Trajectories / seat</th><th>P1 change [95% CI]</th><th>P2 change [95% CI]</th><th>Balanced change [95% CI]</th></tr></thead><tbody id="learningpairs"></tbody></table></section>
<section><h2>Schedule</h2><pre id="queue"></pre></section><section><h2>Recent progress</h2><pre id="events"></pre></section>
<script>
let data={},revision=0;const $=id=>document.getElementById(id),fmt=(x,n=3)=>Number.isFinite(x)?x.toFixed(n):'—';
const interval=(v,ci)=>fmt(v)+'%'+(ci?' ['+ci.map(x=>fmt(x)).join(', ')+']':'');
function xpos(r){return $('axis').value==='round'?r.round:$('axis').value==='targets'?r.cumulative_targets:r.training_seconds/3600}
function layout(title){return {paper_bgcolor:'#19243a',plot_bgcolor:'#19243a',font:{color:'#e2e8f0'},margin:{t:30,r:30,b:60,l:75},uirevision:revision,hovermode:'closest',xaxis:{title:$('axis').selectedOptions[0].text,type:$('logx').checked?'log':'linear',gridcolor:'#344158',minor:{showgrid:true,gridcolor:'#26344a'},tickformat:'.3~g'},yaxis:{title,gridcolor:'#344158',minor:{showgrid:true,gridcolor:'#26344a'},tickformat:'.4~g'},legend:{orientation:'h'}}}
const options={responsive:true,scrollZoom:true,displaylogo:false};
function drawRefresh(){const b=data.leaf_refresh_comparison;if(!b)return;$('refreshsection').hidden=false;
 const s=b.status||{},r=b.evaluations||[];let state=s.kind||'Preparing';
 if(s.label)state+=' · '+s.label;if(s.pool!=null)state+=' · pool '+(s.pool+1)+'/4';
 if(s.total)state+=' · '+s.completed+'/'+s.total+' trajectories';if(s.last!=null)state+=' · latest claim '+(s.last+1);
 $('refreshstate').textContent=state+' · '+(s.utc||'');
 let l=layout('Win rate (%)');l.xaxis={title:'Search updates / neural refresh interval',type:'category',gridcolor:'#344158'};
 l.shapes=[{type:'line',xref:'paper',x0:0,x1:1,y0:50,y1:50,line:{color:'#94a3b8',dash:'dot'}}];
 Plotly.react('refreshplot',[0,1,2].map(i=>({name:i===2?'Balanced':'P'+(i+1),x:r.map(e=>e.label),y:r.map(e=>i===2?e.balanced_win_percent:e.seats[i].win_percent),mode:'markers',marker:{size:10},error_y:error(r,e=>i===2?[e.balanced_win_percent,e.balanced_ci95]:[e.seats[i].win_percent,e.seats[i].ci95])})),l,options);
 $('refreshrows').innerHTML=r.map(e=>'<tr><td>'+e.label+'</td><td>'+e.games_per_seat+'</td>'+e.seats.map(s=>'<td>'+interval(s.win_percent,s.ci95)+'</td>').join('')+'<td>'+interval(e.balanced_win_percent,e.balanced_ci95)+'</td><td>'+fmt(e.seconds/60,2)+'</td></tr>').join('');
 const delta=(v,c)=>fmt(v)+' ['+c.map(x=>fmt(x)).join(', ')+']';
 $('refreshpairs').innerHTML=(b.paired||[]).map(p=>'<tr><td>'+p.candidate_label+'</td><td>'+p.games_per_seat+'</td>'+p.seats.map(s=>'<td>'+delta(s.delta_pp,s.ci95)+'</td>').join('')+'<td>'+delta(p.balanced_delta_pp,p.balanced_ci95)+'</td></tr>').join('');
 $('refreshplan').textContent=JSON.stringify(b.followup||{next:b.config?.followup},null,2);
}
function drawBudget(){const b=data.search_budget_comparison;if(!b)return;$('budgetsection').hidden=false;
 const s=b.status||{},r=b.evaluations||[];let state=s.kind||'Preparing';
 if(s.updates)state+=' · '+s.updates+' updates';if(s.total)state+=' · '+s.completed+'/'+s.total+' trajectories in current pool';
 if(b.total_new_pools)state+=' · '+b.completed_new_pools+'/'+b.total_new_pools+' new pools completed';
 if(s.last!=null)state+=' · latest claim '+(s.last+1);$('budgetstate').textContent=state+' · '+(s.utc||'');
 $('budgetmethod').textContent='Frozen round 49 network vs frozen hybrid 74k. Depth two; target '+(b.config?.games_per_seat||128)+' trajectories per seat and budget. Existing observations retained; shared random streams; linear private-iterate sampling. Training stays paused.';
 let l=layout('Win rate (%)');l.xaxis={title:'CFR updates per local solve (log scale)',type:'log',tickmode:'array',tickvals:b.config?.budgets||r.map(e=>e.updates),gridcolor:'#344158',minor:{showgrid:true,gridcolor:'#26344a'}};
 l.shapes=[{type:'line',xref:'paper',x0:0,x1:1,y0:50,y1:50,line:{color:'#94a3b8',dash:'dot'}}];
 Plotly.react('budgetplot',[0,1,2].map(i=>({name:i===2?'Balanced':'P'+(i+1),x:r.map(e=>e.updates),y:r.map(e=>i===2?e.balanced_win_percent:e.seats[i].win_percent),mode:'lines+markers',error_y:error(r,e=>i===2?[e.balanced_win_percent,e.balanced_ci95]:[e.seats[i].win_percent,e.seats[i].ci95])})),l,options);
 $('budgetrows').innerHTML=r.map(e=>'<tr><td>'+e.updates+'</td><td>'+e.seats[0].games+'</td>'+e.seats.map(s=>'<td>'+interval(s.win_percent,s.ci95)+'</td>').join('')+'<td>'+interval(e.balanced_win_percent,e.balanced_ci95)+'</td><td>'+fmt(e.seconds/60,2)+'</td></tr>').join('');
 const delta=(v,c)=>fmt(v)+' ['+c.map(x=>fmt(x)).join(', ')+']';
 $('budgetpairs').innerHTML=(b.paired||[]).map(p=>'<tr><td>'+p.candidate_updates+' − '+p.baseline_updates+'</td><td>'+(p.games_per_seat||p.seats[0].games||128)+'</td>'+p.seats.map(s=>'<td>'+delta(s.delta_pp,s.ci95)+'</td>').join('')+'<td>'+delta(p.balanced_delta_pp,p.balanced_ci95)+'</td></tr>').join('');
}
function error(rows,get){return {type:'data',symmetric:false,array:rows.map(r=>{let [v,c]=get(r);return c[1]-v}),arrayminus:rows.map(r=>{let [v,c]=get(r);return v-c[0]})}}
function draw(){let es=[...(data.evaluations||[])],tr=data.training||[];
 const progress=data.evaluation_progress;if(progress&&!es.some(e=>e.round===progress.round&&e.label===progress.label))es.push({...progress,label:progress.label+' (partial)'});
 let budgets=[...new Set(es.map(r=>r.updates))];
 let b=budgets.map(u=>{let r=es.filter(e=>e.updates===u);return {name:u+' updates',x:r.map(xpos),y:r.map(e=>e.balanced_win_percent),mode:'lines+markers',error_y:error(r,e=>[e.balanced_win_percent,e.balanced_ci95]),text:r.map(e=>e.label)}});
 let l=layout('Balanced win rate (%)');l.shapes=[{type:'line',xref:'paper',x0:0,x1:1,y0:50,y1:50,line:{color:'#94a3b8',dash:'dot'}}];Plotly.react('balanced',b,l,options);
 Plotly.react('wins',budgets.flatMap(u=>[0,1].map(s=>{let r=es.filter(e=>e.updates===u);return {name:'P'+(s+1)+' / '+u,x:r.map(xpos),y:r.map(e=>e.seats[s].win_percent),mode:'lines+markers',line:{dash:s?'dash':'solid'},error_y:error(r,e=>[e.seats[s].win_percent,e.seats[s].ci95])}})),layout('Seat win rate (%)'),options);
 Plotly.react('loss',[['initial','Before fit'],['all','After fit'],['uniform','Unweighted diagnostic']].map(([k,name])=>({name,x:tr.map(xpos),y:tr.map(r=>k==='initial'?r.fit.initial_rmse.all:r.fit.rmse[k]),mode:'lines+markers'})),layout('Held-out bootstrap RMSE'),options);
 Plotly.react('throughput',[['collection','Collection'],['teacher','Deeper targets'],['fit','Fitting']].map(([k,name])=>({name,x:tr.map(xpos),y:tr.map(r=>(r[k]?.seconds||0)/60),mode:'lines+markers'})),layout('Minutes per round'),options);
 $('rows').innerHTML=es.slice().reverse().map(e=>'<tr><td>'+e.round+' / '+e.label+'</td><td>'+e.updates+'</td><td>'+e.seats[0].games+'</td>'+e.seats.map(s=>'<td>'+interval(s.win_percent,s.ci95)+'</td>').join('')+'<td>'+interval(e.balanced_win_percent,e.balanced_ci95)+'</td><td>'+fmt(e.seconds/60,1)+'</td></tr>').join('');
 const pairs=es.filter(e=>e.paired_vs_start&&!e.label.startsWith('start'));$('learningpairssection').hidden=!pairs.length;
 const delta=(v,c)=>fmt(v)+' ['+c.map(x=>fmt(x)).join(', ')+']';
 $('learningpairs').innerHTML=pairs.map(e=>{const p=e.paired_vs_start;return '<tr><td>'+e.round+' / '+e.label+'</td><td>'+p.games_per_seat+'</td>'+p.seats.map(s=>'<td>'+delta(s.delta_pp,s.ci95)+'</td>').join('')+'<td>'+delta(p.balanced_delta_pp,p.balanced_ci95)+'</td></tr>'}).join('');
}
async function refresh(){try{data=await (await fetch('/data',{cache:'no-store'})).json();let s=data.status||{},a=data.active||s;
 $('state').textContent=(s.kind||'Preparing experiment')+' · '+(s.utc||'');
 $('recipe').textContent=data.config?.training_refresh?'Refresh4 learning branch from round49: 2048 ordinary / 6144 strong search updates. Evaluation fixed at4096 / refresh4; hybrid74k used only for evaluation.':'';
 let evalfrac=100*(a.evaluation_seconds||0)/Math.max(1,(a.training_seconds||0)+(a.evaluation_seconds||0));
 $('cards').innerHTML=[['round',a.round||0],['training hours',fmt((a.training_seconds||0)/3600,2)],['PBS targets',(a.targets||0).toLocaleString()],['accepted fits',a.accepted_rounds||0],['evaluation time',fmt(evalfrac,1)+'%']].map(([k,v])=>'<div><b>'+v+'</b>'+k+'</div>').join('');
 $('stage').textContent=JSON.stringify(s,null,2);$('queue').textContent=data.queue?.note||'Finite optimisation and learning checks before launch.';
 $('events').textContent=(data.events||[]).map(e=>JSON.stringify(e)).join('\n');draw();drawBudget();drawRefresh();
 }catch(e){$('state').textContent='Connection error: '+e}}
function reset(){revision++;draw();drawBudget();drawRefresh()}$('reset').onclick=reset;$('axis').onchange=reset;$('logx').onchange=reset;refresh();setInterval(refresh,5000);
</script></body></html>'''


def preparation(result,folder):
    try:result['evaluation_progress']=json.loads((folder/'evaluation_progress.json').read_text())
    except (OSError,ValueError):pass
    try:result['leaf_refresh_comparison']=json.loads((folder/'leaf_refresh_comparison.json').read_text())
    except (OSError,ValueError):pass
    try:result['search_budget_comparison']=json.loads((folder/'search_budget_comparison.json').read_text())
    except (OSError,ValueError):pass
    if result.get('status',{}).get('kind')=='paused' and not result.get('config',{}).get('training_refresh'):
        result['queue']={'note':'Research training paused at a saved round boundary. Frozen round 49 search-budget comparison; discuss next experiments afterward.'}
    if not result.get('status'):
        try:result['status']=json.loads((folder.parent/'pbs55_learning_20261107'/'pilot_status.json').read_text())
        except (OSError,ValueError):pass
    return result


monitor.transform_result=preparation
if __name__=='__main__':monitor.main()
