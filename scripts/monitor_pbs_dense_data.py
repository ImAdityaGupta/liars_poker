"""Read-only progress and controlled scores for the ordinary-data learner."""
import argparse,calendar,json,time
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from plotly.offline import get_plotlyjs

PAGE=r'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>5v5 · Larger data, cheaper search</title>
<style>body{font:16px system-ui;background:#101923;color:#edf3fa;max-width:1250px;margin:28px auto;padding:0 20px}h1{font-size:28px}h2{font-size:21px}.card{background:#192634;border:1px solid #354859;border-radius:12px;padding:20px;margin:18px 0}p{line-height:1.6}.muted{color:#b4c3d2}.tiles{display:flex;gap:25px;flex-wrap:wrap}.tile strong{font-size:25px;display:block}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:9px;border-bottom:1px solid #354859;text-align:left}.plots{display:grid;grid-template-columns:1fr 1fr}.plot{height:380px}pre{white-space:pre-wrap;font-size:13px}select{padding:6px;background:#192634;color:white}progress{width:100%;height:16px;accent-color:#79c9c0}@media(max-width:800px){.plots{display:block}}</style>
<script src="/plotly.js"></script><h1>5v5 · Larger data, cheaper dense search</h1>
<p class="muted">Half-mixture baseline + neural correction. All legal actions retained. Whole-block play and current-belief value backups.</p>
<div class="card"><h2 id="stage">Loading</h2><p id="detail"></p><progress id="bar" max="1" value="0"></progress><p id="phase"></p><p id="fresh" class="muted"></p><div id="totals" class="tiles"></div></div>
<div class="card"><h2>What is changing?</h2><p id="recipe"></p><p>One frozen teacher collects a cycle. A separate student fits during collection; it becomes the next cycle's teacher. The old round-5 network and Adam state initialize this run. Ordinary visited PBSs supply all new targets. No extra-query pass.</p></div>
<div class="card"><h2>Individual win rates vs hybrid152k</h2><p>512-update evaluation, with compatible hands integrated and independent rollout action controls. 95% CIs across public trajectories. These scores are not exploitability. Training targets use much shorter search.</p><table><thead><tr><th>Policy</th><th>P1 win rate [95% CI]</th><th>P2 win rate [95% CI]</th><th>Trajectories / seat</th></tr></thead><tbody id="scores"></tbody></table></div>
<label>X axis <select id="axis"><option value="targets">New labelled PBSs</option><option value="hours">Training hours</option><option value="fit">Student fit</option></select></label>
<div class="plots"><div id="p1" class="plot"></div><div id="p2" class="plot"></div><div id="fit" class="plot"></div><div id="labels" class="plot"></div></div>
<div class="card"><h2>Validation and settings</h2><pre id="checks"></pre><details><summary>Full configuration</summary><pre id="config"></pre></details></div>
<script>
const $=x=>document.getElementById(x),fmt=x=>Number(x).toFixed(3),opts={responsive:true,scrollZoom:true,displaylogo:false};let state;
function layout(title,x,y){return {title:{text:title,font:{size:17}},paper_bgcolor:'#101923',plot_bgcolor:'#101923',font:{color:'#edf3fa'},margin:{l:75,r:20,t:55,b:65},uirevision:$('axis').value,xaxis:{title:{text:x},gridcolor:'#354859',minor:{showgrid:true,gridcolor:'#233341'},tickformat:'~g'},yaxis:{title:{text:y},gridcolor:'#354859',minor:{showgrid:true,gridcolor:'#233341'},tickformat:'.3~f'},legend:{orientation:'h'}};}
function draw(){const d=state,s=d.status||d.probe_progress||{},sum=d.summary||{},a={...(sum.active||{}),...s},c=sum.config||d.config||{},tr=sum.training||[],es=sum.evaluations||[];
 $('stage').textContent=(d.supervisor?.kind||'Preparing')+' · '+(s.kind||'Benchmark / validation').replaceAll('_',' ');
 $('detail').textContent=Object.entries(s).filter(([k,v])=>['round','collecting_round','last','actor','depth','batch','update','updates','step','total','completed','cumulative_rows','refined_rows','pending_roots','total_per_seat','error'].includes(k)).map(([k,v])=>k.replaceAll('_',' ')+': '+(typeof v==='number'?Number(v.toFixed(2)).toLocaleString():v)).join(' | ');
 $('bar').value=s.total&&s.completed!==undefined?s.completed/s.total:s.updates&&s.update?s.update/s.updates:0;
 $('fresh').textContent=(s.utc?'Last worker event '+Math.round(d.now-Date.parse(s.utc)/1000)+' seconds ago. ':'')+'Fetched '+new Date().toLocaleTimeString();
 const timing=d.opening_progress,ev=d.current_evaluation,liveTraining=(a.training_seconds||0)+(timing&&!ev?timing.elapsed_seconds:0),liveEvaluation=(a.evaluation_seconds||0)+(ev?.elapsed_seconds||0);
 if(ev){
   $('stage').textContent='Evaluating fit '+ev.fit_id+' vs hybrid152k'+(timing?' · shared four-ply opening':' · match trajectories');
   $('phase').textContent='Evaluation started '+new Date(ev.started_utc).toLocaleTimeString()+'. '+(ev.elapsed_seconds/60).toFixed(1)+' minutes elapsed. '+(timing?'Opening '+timing.update+' / '+timing.updates+'; approximately '+(timing.remaining_seconds/60).toFixed(0)+' minutes left on the opening, then the remaining match trajectories. ':'')+'Training resumes automatically after scoring. This evaluation uses '+c.eval_updates+' search updates and '+c.eval_games+' trajectories per seat.';
 }else if(timing){
   $('stage').textContent='Collection cycle '+((a.round||0)+1)+' · shared four-ply opening';
   $('phase').textContent='Opening '+timing.update+' / '+timing.updates+' updates. '+(timing.elapsed_seconds/60).toFixed(1)+' minutes elapsed; '+(timing.remaining_seconds/60).toFixed(0)+' minutes estimated remaining. Then the '+c.updates+'-update local solves produce labels; the first student fit follows approximately '+Number(c.fit_every||8192).toLocaleString()+' new labels. Progress is logged every 32 opening updates (about '+(timing.report_interval_seconds/60).toFixed(1)+' minutes).';
 }else{$('phase').textContent=d.worker_alive===false?'The learner process is not running. Check the latest stage and supervisor status.':'New labels count completed local solves. Student fits and completed cycles are separate milestones.';}
 const tiles=[['Completed cycles',a.round||0],['Student fits',a.fits||0],['New PBS labels',(a.targets||0).toLocaleString()],[timing&&!ev?'Training hours (including opening)':'Recorded training hours',(liveTraining/3600).toFixed(2)],['Evaluation share (including current)',(100*liveEvaluation/Math.max(1,liveTraining+liveEvaluation)).toFixed(1)+'%']];
 $('totals').innerHTML=tiles.map(([k,v])=>'<div class="tile"><strong>'+v+'</strong>'+k+'</div>').join('');
 $('recipe').textContent=c.episodes?c.episodes.toLocaleString()+' trajectories/cycle · '+c.updates+' local updates · '+c.opening_updates+' shared opening updates · '+c.terminal_updates+' terminal updates · '+(100*c.refine_fraction)+'% of ordinary PBSs refined to '+c.refine_updates+' updates · fit every '+c.fit_every.toLocaleString()+' new labels.':'Benchmarking 16 and 32 updates before launch.';
 let rows=es.map(e=>({name:'New fit '+e.fit_id,v:e.unit_4096}));
 if(d.progress?.unit_4096&&!es.some(e=>e.fit_id===d.progress.fit_id))rows.push({name:'Fit '+d.progress.fit_id+' (partial)',v:d.progress.unit_4096});
 if(d.previous?.evaluations?.length){const e=d.previous.evaluations.at(-1);rows.unshift({name:'Previous run, round '+e.round+' (reference)',v:e.unit_4096});}
 $('scores').innerHTML=rows.length?rows.map(r=>'<tr><td>'+r.name+'</td>'+r.v.per_seat.map((v,s)=>'<td>'+fmt(v)+'% ['+r.v.seat_ci95[s].map(fmt).join(', ')+']</td>').join('')+'<td>'+r.v.trajectories_per_seat+'</td></tr>').join(''):'<tr><td colspan="4">The new run has not yet completed a scored evaluation.</td></tr>';
 const axis=$('axis').value,x=e=>axis==='hours'?e.training_seconds/3600:axis==='targets'?e.cumulative_targets:e.fit_id,xlabel=axis==='hours'?'Training time (hours)':axis==='targets'?'Cumulative new labelled PBSs':'Student fit';
 for(let seat=0;seat<2;seat++){let l=layout('P'+(seat+1)+' wins',xlabel,'Win rate (%)');l.shapes=[{type:'line',xref:'paper',x0:0,x1:1,y0:50,y1:50,line:{color:'#708090',dash:'dot'}}];Plotly.react('p'+(seat+1),[{x:es.map(x),y:es.map(e=>e.unit_4096.per_seat[seat]),mode:'lines+markers',error_y:{type:'data',symmetric:false,array:es.map(e=>e.unit_4096.seat_ci95[seat][1]-e.unit_4096.per_seat[seat]),arrayminus:es.map(e=>e.unit_4096.per_seat[seat]-e.unit_4096.seat_ci95[seat][0])}}],l,opts);}
 Plotly.react('fit',[{x:tr.map(x),y:tr.map(e=>e.fit.initial_rmse.all),name:'Before fit',mode:'lines+markers'},{x:tr.map(x),y:tr.map(e=>e.fit.rmse.all),name:'After fit',mode:'lines+markers'}],layout('Held-out search-target error',xlabel,'Weighted RMSE'),opts);
 const ply=sum.replay?.by_ply||{};Plotly.react('labels',[{x:Object.keys(ply),y:Object.values(ply),type:'bar',name:'Replay PBSs'}],layout('Ordinary replay by public ply','Public ply at labelled PBS','PBS count'),opts);
 $('checks').textContent=JSON.stringify({tests:d.gates,selected_updates:d.probe?.selected_updates,batches:d.tuning?.chosen,collection:sum.collection},null,2);$('config').textContent=JSON.stringify(c,null,2);
 if(d.matrix?.status){
   let card=$('matrix-card');if(!card){card=document.createElement('div');card.id='matrix-card';card.className='card';document.querySelector('h1').after(card);}
   const m=d.matrix,s=m.status,fmtCI=(v,ci)=>fmt(v)+'% ['+ci.map(fmt).join(', ')+']';
   card.innerHTML='<h2>Frozen policy comparison panel</h2><p>Training is checkpoint-paused. CALL4: call-only search; HALF0: no-network half-mixture; N006: frozen neural fit 6. Scores below are for the candidate in each seat.</p><p><b>'+String(m.supervisor?.job||s.job||s.kind)+'</b> · '+String(s.kind)+(s.update?' · update '+s.update+' / '+s.updates:'')+(s.completed!==undefined?' · trajectories '+s.completed+' / '+s.total:'')+'</p><div style="overflow-x:auto"><table><tr><th>Candidate</th><th>Opponent</th><th>P1 wins [95% CI]</th><th>P2 wins [95% CI]</th><th>Balanced [95% CI]</th><th>N / seat</th><th>Pool</th></tr>'+((m.results||[]).map(r=>{const v=r.summary;return '<tr><td>'+r.agent+'</td><td>'+r.opponent+'</td><td>'+fmtCI(v.per_seat[0],v.seat_ci95[0])+'</td><td>'+fmtCI(v.per_seat[1],v.seat_ci95[1])+'</td><td>'+fmtCI(v.balanced,v.balanced_ci95)+'</td><td>'+v.trajectories_per_seat+'</td><td>'+(r.previous?'previous':r.complete?'complete':'partial')+'</td></tr>'}).join(''))+'</table></div><p>128 trajectories/seat per fresh cell; exact hand integration and fixed unit rollout controls. Not exploitability.</p>';
   if(m.failure)card.append(Object.assign(document.createElement('pre'),{textContent:m.failure.error}));
   if(m.supervisor?.kind!=='complete'){
     $('stage').textContent='Training paused · comparison panel '+(m.supervisor?.kind||s.kind);
     $('phase').textContent=d.d1?.queue?'Matrix first, then the bounded N006 D1 pilot, then automatic checkpoint resume.':'The saved training checkpoint is retained. The finite evaluation queue fills the matrix; learning remains paused afterward.';
     $('fresh').textContent='Evaluation event: '+(s.utc||'waiting')+' · fetched '+new Date().toLocaleTimeString();
   }
 }
 if(d.d1?.queue){
   const q=d.d1.queue,s=d.d1.status||{};let card=$('d1-card');
   if(!card){card=document.createElement('div');card.id='d1-card';card.className='card';document.querySelector('h1').after(card);}
   card.replaceChildren();card.append(Object.assign(document.createElement('h2'),{textContent:'N006 vs hidden-iteration D1'}));
   card.append(Object.assign(document.createElement('p'),{textContent:q.kind.replaceAll('_',' ')+(q.kind==='running_d1'?' · '+String(s.kind)+(s.update?' '+s.update+'/'+s.updates:''):'')+'. 16 trajectories/seat; 512 search updates; 8 past-state particles. Private scoring draws are hidden from the attacker.'}));
   card.append(Object.assign(document.createElement('p'),{textContent:'Two-hour pilot budget, then resume learning. This is approximate D1, not exact exploitability.'}));
   if(d.d1.results||d.d1.partial)card.append(Object.assign(document.createElement('pre'),{textContent:JSON.stringify(d.d1.results||d.d1.partial,null,2)}));
   if(d.d1.failure)card.append(Object.assign(document.createElement('pre'),{textContent:d.d1.failure.error}));
   if(q.kind==='running_d1'){$('stage').textContent='N006 D1 evaluation';$('phase').textContent='Learning remains checkpoint-paused during the bounded pilot.';$('fresh').textContent='D1 event: '+(s.utc||q.utc);}
 }
 if(d.precision?.queue){
   const q=d.precision.queue,s=d.precision.status||{},plan=d.precision.plan,r=d.precision.results;
   let card=$('precision-card');if(!card){card=document.createElement('div');card.id='precision-card';card.className='card';document.querySelector('h1').after(card);}
   card.replaceChildren();card.append(Object.assign(document.createElement('h2'),{textContent:'N006 D1 precision campaign'}));
   card.append(Object.assign(document.createElement('p'),{textContent:'Target: approximately ±1 percentage point at 95% confidence for the mean of P1 and P2 win rates. Eight past-state particles; exact 512-iterate current-block integration. Opening artifacts and game prefixes are saved for resume.'}));
   card.append(Object.assign(document.createElement('p'),{textContent:String(q.kind).replaceAll('_',' ')+' · '+String(s.kind||'waiting')+(s.update?' '+s.update+'/'+s.updates:'')+(s.completed!==undefined?' '+s.completed+'/'+s.total:'')}));
   card.append(Object.assign(document.createElement('p'),{textContent:plan?'Independent confirmation allocation: P1 '+plan.planned[0]+', P2 '+plan.planned[1]+'. Pilot samples excluded from the final estimate.':'First run an independent 20-P1 / 64-P2 variance pilot, then freeze coefficients and sample counts. The two seats have separate budgets.'}));
   if(r?.seats){const table=document.createElement('table');table.innerHTML='<tr><th>Seat</th><th>Completed</th><th>Win % [95% CI]</th></tr>'+r.seats.map((v,i)=>'<tr><td>P'+(i+1)+'</td><td>'+(v?.n||0)+'</td><td>'+(v?fmt(v.win_percent)+' ['+v.ci95.map(fmt).join(', ')+']':'pending')+'</td></tr>').join('');card.append(table);}
   if(r?.balanced)card.append(Object.assign(document.createElement('p'),{textContent:(r.complete?'Final':'Interim, descriptive')+' combined: '+fmt(r.balanced.win_percent)+'% ['+r.balanced.ci95.map(fmt).join(', ')+']; half-width '+fmt(r.balanced.half_width_pp)+'pp.'}));
   if(q.kind==='running_precision'||q.kind==='validating'){$('stage').textContent='N006 D1 precision · '+String(s.kind||q.kind).replaceAll('_',' ');$('phase').textContent='Learning is checkpoint-paused; it resumes automatically after this campaign. No actual private search draw is exposed to the attacker.';$('fresh').textContent='Precision event: '+(s.utc||q.utc)+' · fetched '+new Date().toLocaleTimeString();}
 }
 if(d.handoff?.status){
   const h=d.handoff,s=h.status,r=h.results||{};
   let card=$('handoff-card');if(!card){card=document.createElement('div');card.id='handoff-card';card.className='card';document.querySelector('h1').after(card);}
   card.replaceChildren();card.append(Object.assign(document.createElement('h2'),{textContent:'Handoff depth study: fixed N006 opening'}));
   card.append(Object.assign(document.createElement('p'),{textContent:'N006 learned suffix, HALF0 two/four-ply blocks, and GROW selective expansion. Same frozen D1(N006) opponent; these are not own-attacker exploitability measurements. '+(h.confirmation_queue?.kind==='precision_resumed'?'Original precision evaluation has resumed.':'Original precision evaluation is suspended with progress retained.')}));
   const table=document.createElement('table');table.innerHTML='<tr><th>Suffix</th><th>Seat</th><th>Streams</th><th>Win % [descriptive 95% CI]</th><th>Paired change vs N006 (pp)</th></tr>';
   for(const seat of ['p1','p2']){for(const [tag,v] of Object.entries(r[seat]?.individual||{})){const delta=r[seat]?.paired?.[tag];table.innerHTML+='<tr><td>'+tag+'</td><td>'+seat.toUpperCase()+'</td><td>'+v.n+'</td><td>'+fmt(v.win_percent)+(v.ci95?' ['+v.ci95.map(fmt).join(', ')+']':'')+'</td><td>'+(delta?fmt(delta.gain_pp)+(delta.ci95?' ['+delta.ci95.map(fmt).join(', ')+']':''):'reference')+'</td></tr>';}}
   card.append(table);
   const confirm=r.splits?.confirmation;
   if(confirm&&Object.keys(confirm.p1?.individual||{}).length){
     card.append(Object.assign(document.createElement('h3'),{textContent:'Fresh confirmation only (pilot streams 0-15 excluded)'}));
     const ct=document.createElement('table');ct.innerHTML='<tr><th>Suffix</th><th>Seat</th><th>N</th><th>Win % [95% CI]</th><th>Paired change (pp)</th></tr>';
     for(const seat of ['p1','p2'])for(const [tag,v] of Object.entries(confirm[seat]?.individual||{})){const delta=confirm[seat]?.paired?.[tag];ct.innerHTML+='<tr><td>'+tag+'</td><td>'+seat.toUpperCase()+'</td><td>'+v.n+'</td><td>'+fmt(v.win_percent)+(v.ci95?' ['+v.ci95.map(fmt).join(', ')+']':'')+'</td><td>'+(delta?fmt(delta.gain_pp)+(delta.ci95?' ['+delta.ci95.map(fmt).join(', ')+']':''):'reference')+'</td></tr>';}
     card.append(ct);
   }
   if(h.confirmation_queue?.kind!=='precision_resumed'){
   $('stage').textContent='Handoff research · '+String(s.kind).replaceAll('_',' ');
   $('detail').textContent=[s.variant,s.seat!==undefined?'P'+(s.seat+1):'',s.game!==undefined?'stream '+s.game:'',s.update?'update '+s.update+'/'+s.updates:'',s.latest_claim?'latest claim '+s.latest_claim:''].filter(Boolean).join(' · ');
   $('phase').textContent=s.error||'Independent research stores preserve the production evaluation. Whole blocks are retained; no mid-block re-solve.';
   $('fresh').textContent='Research event: '+s.utc+' · fetched '+new Date().toLocaleTimeString();
   }
 }
 if(d.research){
   let card=$('research-card');if(!card){card=document.createElement('div');card.id='research-card';card.className='card';document.querySelector('h1').after(card);}
   card.replaceChildren();card.append(Object.assign(document.createElement('h2'),{textContent:'Actual-PBS depth and branch-selection diagnostics'}));
   const entries=Object.entries(d.research).filter(([k,v])=>v.status);
   const table=document.createElement('table');table.innerHTML='<tr><th>Study</th><th>Stage</th><th>Position / method</th><th>Updates</th><th>Last event (UTC)</th></tr>';
   for(const [name,v] of entries){const s=v.status;table.innerHTML+='<tr><td>'+name+'</td><td>'+s.kind+'</td><td>'+[s.root!==undefined?'root '+s.root:'',s.method,s.last!==undefined?'claim '+(s.last+1):''].filter(Boolean).join(' / ')+'</td><td>'+(s.update?s.update+' / '+s.updates:'')+'</td><td>'+(s.utc||'')+'</td></tr>';}
   card.append(table);card.append(Object.assign(document.createElement('p'),{textContent:'Local diagnostics use actual encountered belief states. Full-tail best responses certify only that conditional game; selective-search agreement is not whole-game exploitability.'}));
   const active=entries.filter(([k,v])=>!['complete','failed','waiting'].includes(v.status.kind)).sort((a,b)=>b[1].status.utc.localeCompare(a[1].status.utc));
   if(active.length){const [name,v]=active[0],s=v.status;$('stage').textContent='Research: '+name;$('detail').textContent=s.kind+(s.root!==undefined?' / root '+s.root:'')+(s.method?' / '+s.method:'');$('fresh').textContent='Research event: '+s.utc+' / fetched '+new Date().toLocaleTimeString();$('bar').value=s.updates?(s.update||0)/s.updates:0;}
 }
 if(d.recursive?.status){
   const s=d.recursive.status,rows=d.recursive.results||[];
   let card=$('recursive-card');if(!card){card=document.createElement('div');card.id='recursive-card';card.className='card';document.querySelector('h1').after(card);}
   card.replaceChildren();card.append(Object.assign(document.createElement('h2'),{textContent:'Compact hands + recursive HALF0 search'}));
   card.append(Object.assign(document.createElement('p'),{textContent:'GPU implementation and timing screens. Original handoff comparison and precision workers are paused. Root-policy distance is a diagnostic, not exploitability.'}));
   const table=document.createElement('table');table.innerHTML='<tr><th>Screen / root</th><th>Method</th><th>Hands</th><th>Final updates</th><th>Total seconds</th><th>Reused solve seconds</th><th>Root TV (%)</th></tr>';
   for(const r of rows.slice(-16))table.innerHTML+='<tr><td>'+r.mode+' / '+r.root+'</td><td>'+r.method+'</td><td>'+r.hands.join(' / ')+'</td><td>'+r.updates+'</td><td>'+Number(r.total_seconds).toFixed(2)+'</td><td>'+(r.reused_solve_seconds!==undefined?Number(r.reused_solve_seconds).toFixed(2):'—')+'</td><td>'+Number(100*r.root_tv_to_saved_full4).toFixed(3)+'</td></tr>';
   card.append(table);$('stage').textContent='Compact recursive search · '+String(s.kind).replaceAll('_',' ');
   $('detail').textContent=[s.mode,s.root!==undefined?'root '+s.root:'',s.method,s.update?'update '+s.update+'/'+s.updates:'',s.completed!==undefined?'case '+s.completed+'/'+s.total:''].filter(Boolean).join(' · ');
   $('phase').textContent=s.error||'No learned correction. Fixed support per block, all legal actions retained, whole-block private-iterate play.';
   $('fresh').textContent='GPU event: '+s.utc+' · fetched '+new Date().toLocaleTimeString();
   $('bar').value=s.updates?(s.update||0)/s.updates:s.total?(s.completed||0)/s.total:0;
 }
 if(d.recursive_matches?.status){
   const q=d.recursive_matches,s=q.status,r=q.results||{},names=['N006','HALF2','HALF4','CG246','CG46'];
   let card=$('recursive-match-card');
   if(!card){card=document.createElement('div');card.id='recursive-match-card';card.className='card';
     card.innerHTML='<h2>Compact recursive search: whole-game scores</h2><p>Same frozen N006 opening and D1(N006) opponent. CG246 grows from two to four/six plies; CG46 starts with four and extends to six. 512 final updates; 0.01% omitted probability budget. Earlier jobs remain paused.</p><p id="recursive-match-progress"></p><div style="overflow-x:auto"><table><thead><tr><th>Suffix</th><th>P1 wins [95% CI]</th><th>P2 wins [95% CI]</th><th>Equal-seat mean [95% CI]</th></tr></thead><tbody id="recursive-match-scores"></tbody></table></div><div class="plots"><div class="plot" id="recursive-match-p1"></div><div class="plot" id="recursive-match-p2"></div></div><p class="muted">64 matched public trajectories/seat. Exact hand integration + fixed unit reply control. Historical HALF2/HALF4 scores may have smaller N. Descriptive Monte Carlo intervals; not fresh own-D1 exploitability.</p>';
     document.querySelector('h1').after(card);}
   const cell=z=>!z?'Pending':fmt(z.win_percent)+'% ['+(z.ci95?z.ci95.map(fmt).join(', '):'pending')+']'+(z.n!==undefined?' · n='+z.n:'');
   $('recursive-match-scores').innerHTML=names.map(tag=>'<tr><td>'+tag+'</td><td>'+cell(r.p1?.individual?.[tag])+'</td><td>'+cell(r.p2?.individual?.[tag])+'</td><td>'+cell(r.balanced?.[tag])+'</td></tr>').join('');
   $('recursive-match-progress').textContent=(r.completed||0)+' / '+(r.total||384)+' scheduled records (including reused N006). '+String(s.kind).replaceAll('_',' ')+(s.variant?' · '+s.variant:'')+(s.seat!==undefined?' · P'+(s.seat+1):'')+(s.game!==undefined?' · stream '+(s.game+1)+'/64':'');
   for(let seat=0;seat<2;seat++){
     const rs=names.map(tag=>({tag,z:r['p'+(seat+1)]?.individual?.[tag]})).filter(v=>v.z);
     const l=layout('P'+(seat+1)+' wins vs frozen D1(N006)','Suffix policy','Win rate (%)');l.uirevision='compact-matches';
     Plotly.react('recursive-match-p'+(seat+1),[{x:rs.map(v=>v.tag),y:rs.map(v=>v.z.win_percent),mode:'markers',marker:{size:10},
       text:rs.map(v=>'n='+v.z.n),error_y:{type:'data',symmetric:false,array:rs.map(v=>v.z.ci95?v.z.ci95[1]-v.z.win_percent:0),arrayminus:rs.map(v=>v.z.ci95?v.z.win_percent-v.z.ci95[0]:0)}}],l,opts);
   }
   $('stage').textContent='Compact whole-game comparison · '+String(s.kind).replaceAll('_',' ');
   $('detail').textContent=[s.variant,s.seat!==undefined?'P'+(s.seat+1):'',s.game!==undefined?'stream '+(s.game+1)+'/64':'',s.update?'CFR '+s.update+'/'+s.updates:'',s.stage!==undefined?'stage '+s.stage:''].filter(Boolean).join(' · ');
   $('phase').textContent=s.error||'All original jobs remain paused. Every trajectory is saved; scoring continues automatically to 64 streams per seat.';
   $('fresh').textContent='Worker event: '+s.utc+' · fetched '+new Date().toLocaleTimeString();
   $('bar').value=(r.completed||0)/(r.total||384);
 }
 if(d.runtime?.kind==='blocked_cuda'){
   $('stage').textContent='GPU unavailable · experiments stopped';
   $('detail').textContent=d.runtime.error||'CUDA probe failed';
   $('phase').textContent='Completed matrix results and the training checkpoint are retained. D1 has not started. No CPU fallback is running.';
   $('fresh').textContent='CUDA check: '+d.runtime.utc+' · fetched '+new Date().toLocaleTimeString();
 }
}
async function refresh(){try{state=await (await fetch('/api/state',{cache:'no-store'})).json();draw();}catch(e){$('stage').textContent='Dashboard error';$('detail').textContent=String(e);}}
$('axis').onchange=()=>draw();refresh();setInterval(refresh,10000);
</script>'''

def main(a):
    out=Path(a.out);js=get_plotlyjs().encode()
    event_cache={'stamp':None,'evaluation':None}
    def read(path):
        try:return json.loads(path.read_text())
        except (OSError,ValueError):return None
    def state():
        data={k:read(out/f) for k,f in dict(status='status.json',summary='summary.json',supervisor='supervisor.json',config='config.json',progress='evaluation_progress.json',probe='probe.json',probe_progress='probe_progress.json',gates='gates.json',tuning='batch_tuning.json').items()}
        data['previous']=read(Path('artifacts/pbs_current_half_20261116/summary.json'));data['now']=time.time()
        data['runtime']=read(Path('artifacts/pbs_overnight_review_20261117/runtime.json'))
        matrix=Path('artifacts/pbs_matrix_extension_20261116')
        if matrix.exists():data['matrix']={k:read(matrix/f) for k,f in dict(status='status.json',supervisor='supervisor.json',results='results.json',failure='failure.json').items()}
        d1=Path('artifacts/pbs_n006_d1_20261116')
        if d1.exists():data['d1']={k:read(d1/(k+'.json')) for k in ('queue','status','results','partial','failure')}
        precision=Path('artifacts/pbs_n006_precision_20261117')
        if precision.exists():data['precision']={k:read(precision/(k+'.json')) for k in ('queue','status','results','plan')}
        handoff=Path('artifacts/pbs_handoff_20261118')
        if handoff.exists():data['handoff']={k:read(handoff/(k+'.json')) for k in ('status','results','manifest','confirmation_queue')}
        data['research']={}
        recursive=Path('artifacts/pbs_recursive_20261118')
        if recursive.exists():data['recursive']={k:read(recursive/(k+'.json')) for k in ('status','results','queue')}
        matches=Path('artifacts/pbs_recursive_matches_20261118')
        if matches.exists():data['recursive_matches']={k:read(matches/(k+'.json')) for k in ('status','results','manifest')}
        for name,folder in [('Frontier screen','pbs_frontier_20261118'),('HALF batching','pbs_half_fast_20261118'),('Terminal certificate','pbs_tail_oracle_20261118'),('Packing numerics','pbs_half_packing_audit_20261118'),('Equal-cost selection','pbs_frontier_cost_20261118'),('Belief sensitivity','pbs_belief_tail_20261118'),('Growing tree','pbs_growing_20261118'),('Value-error probe','pbs_probe_selection_20261118'),('Compact terminal','pbs_compact_terminal_20261118'),('Root-action bundles','pbs_bundle_selection_20261118')]:
            root=Path('artifacts')/folder
            if root.exists():data['research'][name]={'status':read(root/'status.json')}
        worker=read(out/'worker_pid.json') or {}
        try:data['worker_alive']=b'run_pbs_dense_data.py' in Path(f'/proc/{int(worker["pid"])}/cmdline').read_bytes()
        except (KeyError,OSError,ValueError):data['worker_alive']=False
        # Search logs intentionally share event names between collection and
        # evaluation. Retain the latest enclosing evaluation marker to disambiguate.
        try:
            events=out/'events.jsonl';stat=events.stat();stamp=(stat.st_mtime_ns,stat.st_size)
            if stamp!=event_cache['stamp']:
                event_cache.update(stamp=stamp,evaluation=None)
                with events.open('rb') as f:
                    f.seek(max(0,stat.st_size-524288));lines=f.read().splitlines()
                for line in reversed(lines):
                    try:event=json.loads(line)
                    except ValueError:continue
                    if event.get('kind') in ('evaluation_start','evaluation_complete'):
                        if event['kind']=='evaluation_start':event_cache['evaluation']=event
                        break
            event=event_cache['evaluation']
            if event and data['worker_alive']:
                started=calendar.timegm(time.strptime(event['utc'],'%Y-%m-%dT%H:%M:%SZ'))
                data['current_evaluation']=dict(fit_id=event['fit_id'],started_utc=event['utc'],elapsed_seconds=max(0.,data['now']-started))
        except OSError:pass
        s=data['status'] or {};summary=data['summary'] or {};collection=summary.get('collection') or {}
        if data['worker_alive'] and s.get('kind')=='broad_search' and s.get('last')==-1 and (collection.get('stage')=='opening' or data.get('current_evaluation')) and s.get('update',0)>0:
            reported=float(s['seconds']);per_update=reported/s['update']
            # UTC timestamps; extrapolate at most two logging intervals so a
            # stalled worker cannot silently accumulate unlimited progress.
            stamp=calendar.timegm(time.strptime(s['utc'],'%Y-%m-%dT%H:%M:%SZ'))
            age=max(0.,data['now']-stamp);elapsed=reported+min(age,64*per_update)
            data['opening_progress']=dict(update=s['update'],updates=s['updates'],elapsed_seconds=elapsed,
                remaining_seconds=max(0.,reported*(s['updates']/s['update'])-elapsed),report_interval_seconds=32*per_update)
        return data
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path=self.path.split('?')[0]
            if path=='/api/state':data=json.dumps(state()).encode();kind='application/json'
            elif path=='/plotly.js':data=js;kind='application/javascript'
            else:data=PAGE.encode();kind='text/html; charset=utf-8'
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','max-age=86400' if path=='/plotly.js' else 'no-store');self.end_headers();self.wfile.write(data)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('0.0.0.0',a.port),Handler).serve_forever()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--port',type=int,default=18810);main(p.parse_args())
