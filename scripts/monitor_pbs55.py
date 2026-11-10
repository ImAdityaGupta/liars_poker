"""5v5 research dashboard: fixed74k opponent, no exploitability mislabel."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import monitor_pbs30 as monitor
monitor.HTML=monitor.HTML.replace('PBS30 learning','PBS5v5 learning').replace('30-claim PBS learning','5v5 PBS learning').replace(
    'Measured attack gap','Combined deficit against frozen74k').replace(
    'D1 is approximate; intervals cover game sampling only.','Fixed-opponent matches, NOT exploitability. 95% intervals cover trajectory sampling.').replace(
    'Measured gap (%)','Fixed-opponent deficit (%)').replace('historical policy','showdown74k').replace(
    'Corrected protocol shown once available; earlier numerical protocols remain in the records below.',
    'Frozen showdown5v5 update74k in both seats. Independent trajectories, exact hand integration.').replace(
    'Held-out target RMSE','Held-out bootstrap target RMSE').replace('Evaluation queue','Run configuration').replace(
    'a=data.active||s','a={...(data.active||s),round:s.round??data.active?.round}')

# Opening-depth comparison is kept separate from the training learning curve.
monitor.HTML=monitor.HTML.replace('<label><input id="logx"', '''
<section id="depthpanel" style="display:none"><h2>Frozen round 29: opening depth comparison</h2>
<small>Same network and frozen 74k opponent. Depth 2 throughout versus depth 4 opening, then depth 2.
512 CFR+ updates; independently linearly sampled private iterates. Frozen round-29 comparison.</small>
<p id="depthstate"></p><div class="plot" id="depthwins"></div>
<div class="plot" id="depthbalanced"></div>
<table><thead><tr><th>Policy</th><th>Trajectories / seat</th><th>P1 win [95% CI]</th><th>P2 win [95% CI]</th><th>Balanced win [95% CI]</th><th>Minutes</th></tr></thead><tbody id="depthrows"></tbody></table>
<p id="depthpaired"></p><small>Only completed, preassigned cohorts enter these plots. Intervals cover trajectory sampling, not exploitability or network error. Scroll to zoom; drag to inspect; double-click to reset.</small></section>
<label><input id="logx"''')
monitor.HTML=monitor.HTML.replace('function draw(){', '''
function drawDepth(){
 let c=data.depth_comparison;if(!c)return;
 document.getElementById('depthpanel').style.display='block';let s=c.status||{};
 let note=s.kind==='comparison_complete_training_paused'?'Comparison complete':s.kind||'waiting';if(s.opening_depth)note+=' | depth '+s.opening_depth+' opening';
 if(s.iteration)note+=' | opening CFR+ '+s.iteration+'/'+s.updates+' ('+(s.seconds/60).toFixed(1)+' min)';
 if(s.last!=null)note+=' | continuation solve after claim '+s.last;
 if(s.cohort_end)note+=' | working towards '+s.cohort_end+' complete trajectories/seat';
 if(s.completed_per_seat)note+=' | '+s.completed_per_seat+'/'+s.target_per_seat+' trajectories/seat';
 if(s.error)note+=' | '+s.error;
 document.getElementById('depthstate').textContent=note;
 let curves=c.curves||[],colors=['#38bdf8','#fbbf24'];
 function dl(title){let l=layout(title);l.uirevision='depth-comparison';l.xaxis={title:'Completed trajectories per seat',gridcolor:'#334155',minor:{showgrid:true,gridcolor:'#25334a'},tickformat:',d'};return l}
 let traces=[2,4].flatMap((d,j)=>[0,1].map(seat=>{let a=curves.filter(p=>p.opening_depth===d);return {name:'Depth '+d+' opening / P'+(seat+1),x:a.map(p=>p.n),y:a.map(p=>p.seats[seat].win_percent),mode:'lines+markers',line:{color:colors[j],dash:seat?'dash':'solid'},error_y:{type:'data',symmetric:false,array:a.map(p=>p.seats[seat].ci95[1]-p.seats[seat].win_percent),arrayminus:a.map(p=>p.seats[seat].win_percent-p.seats[seat].ci95[0])}}}));
 Plotly.react('depthwins',traces,dl('Win rate (%)'),{responsive:true,scrollZoom:true});
 Plotly.react('depthbalanced',[2,4].map((d,j)=>{let a=curves.filter(p=>p.opening_depth===d);return {name:'Depth '+d+' opening / balanced',x:a.map(p=>p.n),y:a.map(p=>p.balanced_win_percent),mode:'lines+markers',line:{color:colors[j]},error_y:{type:'data',symmetric:false,array:a.map(p=>p.balanced_ci95[1]-p.balanced_win_percent),arrayminus:a.map(p=>p.balanced_win_percent-p.balanced_ci95[0])}}}),dl('Balanced win rate (%)'),{responsive:true,scrollZoom:true});
 document.getElementById('depthrows').innerHTML=[2,4].map(d=>curves.filter(p=>p.opening_depth===d).at(-1)).filter(Boolean).map(p=>'<tr><td>'+p.label+'</td><td>'+p.n+'</td>'+p.seats.map(z=>'<td>'+interval(z.win_percent,z.ci95)+'</td>').join('')+'<td>'+interval(p.balanced_win_percent,p.balanced_ci95)+'</td><td>'+(p.seconds/60).toFixed(1)+'</td></tr>').join('');
 let p=(c.paired||[]).at(-1);document.getElementById('depthpaired').textContent=p?'Paired depth 4 minus depth 2 ('+p.n+'/seat): '+p.seats.map((z,i)=>'P'+(i+1)+' '+fmt(z.delta_pp)+' pp ['+z.ci95.map(fmt).join(', ')+']').join('; '):'Paired difference will appear after both variants complete the same cohort.';
}
function draw(){drawDepth();''')
def preparation(result,folder):
    try:result['two_action_experiment']=json.loads((folder/'two_action_experiment.json').read_text())
    except (OSError,ValueError):pass
    try:result['round_speed_experiment']=json.loads((folder/'round_speed_experiment.json').read_text())
    except (OSError,ValueError):pass
    try:result['speed_experiment']=json.loads((folder/'speed_experiment.json').read_text())
    except (OSError,ValueError):pass
    try:result['depth_comparison']=json.loads((folder/'depth_comparison.json').read_text())
    except (OSError,ValueError):pass
    if not result.get('status'):
        try:
            tuning=json.loads((folder.parent/'tuning_progress.json').read_text())
            result['status']=dict(kind='preparation: '+tuning.get('stage','checks'),selected=tuning.get('selected'),
                note='Training starts only after the frozen74k policy and all GPU gates pass.')
        except (OSError,ValueError):pass
    return result
monitor.transform_result=preparation

monitor.HTML=monitor.HTML.replace('<section id="depthpanel"', '''
<section id="speedpanel" style="display:none"><h2>Value/search speed experiment</h2>
<p id="speedstate"></p><small>Main training paused at a saved boundary. Algebraic range caching and a separately fitted 616-input model. Timings include full CFR updates; RMSE is against saved bootstrap targets, not exploitability.</small>
<table><thead><tr><th>Method</th><th>Latest claim</th><th>Batch</th><th>ms / root / CFR update</th><th>Peak GiB</th></tr></thead><tbody id="speedrows"></tbody></table>
<p id="speedfits"></p></section>
<section id="depthpanel"''')
monitor.HTML=monitor.HTML.replace('function draw(){drawDepth();', '''
function drawSpeed(){
 let e=data.speed_experiment;if(!e)return;
 document.getElementById('speedpanel').style.display='block';let s=e.status||{},a=e.summary||{};
 document.getElementById('speedstate').textContent=(s.kind||'Waiting')+' | '+(s.model||'')+(s.step?' | fitting '+s.step+'/'+s.total:'')+(s.batch?' | batch '+s.batch:'')+(s.last!=null?' | claim '+s.last:'')+' | '+(s.utc||'')+(s.error?' | '+s.error:'');
 let rows=(a.cache_parity||[]).flatMap(r=>[{...r.baseline,model:'Original wide'},{...r.cached,model:'Wide cached ('+r.speedup.toFixed(2)+'x)'}]).concat(a.benchmarks||[]);
 document.getElementById('speedrows').innerHTML=rows.map(r=>'<tr><td>'+r.model+'</td><td>'+r.last+'</td><td>'+r.batch+'</td><td>'+(r.oom?'Memory limit':r.milliseconds_per_root_update.toFixed(3))+'</td><td>'+(r.peak_gib?.toFixed(2)||'—')+'</td></tr>').join('');
 document.getElementById('speedfits').textContent=(a.fits||[]).map(r=>r.model+': held-out RMSE '+r.heldout.all.toFixed(4)+'; reachable-hand RMSE '+r.heldout.reachable.toFixed(4)+'; fitted '+r.fit.selected_step+' updates').join(' | ');
}
function draw(){drawSpeed();drawDepth();''')
monitor.HTML=monitor.HTML.replace('<section id="speedpanel"', '''
<section id="roundspeedpanel" style="display:none"><h2>Complete training-round speed comparison</h2>
<p id="roundspeedstate"></p><small>Finite comparison; original round59 remains paused. Same 512 search updates and 2,000 fitting updates. 128 collection trajectories per round. Compact uses a separately fitted value model; whole-round differences also include changed trajectories.</small>
<div class="plot" id="roundspeedplot"></div>
<table><thead><tr><th>Path</th><th>Round</th><th>Collection (min)</th><th>Fit (s)</th><th>Total (min)</th><th>PBS targets</th><th>Batch</th></tr></thead><tbody id="roundspeedrows"></tbody></table>
<p id="roundspeedquality"></p></section>
<section id="speedpanel"''')
monitor.HTML=monitor.HTML.replace('function draw(){drawSpeed();drawDepth();', '''
function drawRoundSpeed(){
 let e=data.round_speed_experiment;if(!e)return;
 document.getElementById('roundspeedpanel').style.display='block';let s=e.status||{},a=e.summary||{};
 document.getElementById('roundspeedstate').textContent=(s.kind||'Waiting')+' | '+(s.variant||'')+(s.round?' | round '+s.round:'')+(s.last!=null?' | claim '+s.last:'')+(s.step?' | fit '+s.step+'/'+s.total:'')+(s.completed!=null?' | '+s.completed+'/'+s.total+' evaluation trajectories':'')+' | '+(s.utc||'')+(s.error?' | '+s.error:'');
 let rows=a.rounds||[];
 document.getElementById('roundspeedrows').innerHTML=rows.map(r=>'<tr><td>'+r.variant+'</td><td>'+r.round+'</td><td>'+(r.collection.seconds/60).toFixed(2)+'</td><td>'+r.fit.seconds.toFixed(1)+'</td><td>'+((r.training_seconds+r.save_seconds)/60).toFixed(2)+'</td><td>'+r.collection.targets+'</td><td>'+r.batch+'</td></tr>').join('');
 let l=layout('Minutes per complete training round');l.uirevision='round-speed';l.xaxis={title:'Benchmark round',dtick:1,gridcolor:'#334155'};l.yaxis.type='linear';
 Plotly.react('roundspeedplot',['wide','compact_shared'].map(v=>{let z=rows.filter(r=>r.variant===v);return {name:v,x:z.map(r=>r.round),y:z.map(r=>(r.training_seconds+r.save_seconds)/60),mode:'lines+markers'}}),l,{responsive:true,scrollZoom:true});
 document.getElementById('roundspeedquality').textContent=(a.whole_round_speedup?'Complete-round speedup: '+a.whole_round_speedup.toFixed(2)+'x. ':'')+(a.evaluations||[]).map(r=>r.variant+': '+r.seats.map((z,i)=>'P'+(i+1)+' '+interval(z.win_percent,z.ci95)).join('; ')).join(' | ')+(a.paired_quality?' | Paired compact minus wide: '+a.paired_quality.map(z=>'P'+(z.seat+1)+' '+z.delta_pp.toFixed(2)+' pp ['+z.ci95.map(v=>v.toFixed(2)).join(', ')+']').join('; '):'');
}
function draw(){drawRoundSpeed();drawSpeed();drawDepth();''')
monitor.HTML=monitor.HTML.replace('<section id="roundspeedpanel"', '''
<section id="twoactionpanel" style="display:none"><h2>Specialised depth-2 solver and hybrid initialisation</h2>
<p id="twoactionstate"></p><small>Frozen compact value network. Same legal actions and exact CALLs. Hybrid seeds positive regrets; only real CFR iterates enter linear sampling. Fixed-opponent matches, not exploitability.</small>
<table><thead><tr><th>Claim / actor</th><th>Target accumulation</th><th>Generic seconds</th><th>Direct seconds</th><th>Speedup</th></tr></thead><tbody id="twoactiontimings"></tbody></table>
<table><thead><tr><th>Policy</th><th>Updates</th><th>P1 win [95% CI]</th><th>P2 win [95% CI]</th><th>Minutes</th></tr></thead><tbody id="twoactionmatches"></tbody></table>
<p id="twoactionpaired"></p></section>
<section id="roundspeedpanel"''')
monitor.HTML=monitor.HTML.replace('function draw(){drawRoundSpeed();drawSpeed();drawDepth();', '''
function drawTwoAction(){
 let e=data.two_action_experiment;if(!e)return;let s=e.status||{},a=e.summary||{};
 document.getElementById('twoactionpanel').style.display='block';
 document.getElementById('twoactionstate').textContent=(s.kind||'Waiting')+' | '+(s.variant||'')+(s.last!=null?' | claim '+s.last:'')+(s.batch?' | batch '+s.batch:'')+(s.completed!=null?' | '+s.completed+'/'+s.total+' trajectories':'')+' | '+(s.utc||'')+(s.error?' | '+s.error:'');
 document.getElementById('twoactiontimings').innerHTML=(a.timings||[]).map(r=>'<tr><td>'+r.last+' / P'+(r.actor+1)+'</td><td>'+r.targets+'</td><td>'+r.generic.seconds.toFixed(3)+'</td><td>'+r.direct.seconds.toFixed(3)+'</td><td>'+r.speedup.toFixed(2)+'x</td></tr>').join('');
 document.getElementById('twoactionmatches').innerHTML=(a.evaluations||[]).map(r=>'<tr><td>'+r.variant+'</td><td>'+r.updates+'</td>'+r.seats.map(z=>'<td>'+interval(z.win_percent,z.ci95)+'</td>').join('')+'<td>'+(r.seconds/60).toFixed(2)+'</td></tr>').join('');
 document.getElementById('twoactionpaired').textContent=(a.paired||[]).map(r=>r.variant+' minus '+(r.reference||'cold512')+': '+r.seats.map(z=>'P'+(z.seat+1)+' '+z.delta_pp.toFixed(2)+' pp ['+z.ci95.map(v=>v.toFixed(2)).join(', ')+']').join('; ')).join(' | ');
}
function draw(){drawTwoAction();drawRoundSpeed();drawSpeed();drawDepth();''')
if __name__=='__main__':monitor.main()
