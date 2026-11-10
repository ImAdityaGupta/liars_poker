"""Existing interactive PBS dashboard, with fresh-run data and query diagnostics."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import monitor_pbs55_weighted as weighted

monitor=weighted.monitor
monitor.HTML=monitor.HTML.replace('5v5 PBS: self-play learning','5v5 PBS: fresh data and query learning')
monitor.HTML=monitor.HTML.replace('deeper teacher targets','internal search-query targets')
monitor.HTML=monitor.HTML.replace('5v5 weighted self-play','5v5 fresh data + search-query learning')
monitor.HTML=monitor.HTML.replace('5v5 weighted learning','5v5 fresh data + search-query learning')
monitor.HTML=monitor.HTML.replace("$('recipe').textContent=data.config?.training_refresh?'Refresh4 learning branch from round49: 2048 ordinary / 6144 strong search updates. Evaluation fixed at4096 / refresh4; hybrid74k used only for evaluation.':'';",
                                "$('recipe').textContent=data.config?.recipe_text||'';")
monitor.HTML=monitor.HTML.replace("['PBS targets',(a.targets||0).toLocaleString()]",
    "['PBS targets',(a.targets||0).toLocaleString()],['Replay rows',(a.replay_rows||0).toLocaleString()],['Query labels',(a.query_targets||0).toLocaleString()]")
monitor.HTML=monitor.HTML.replace("['training hours',fmt((a.training_seconds||0)/3600,2)]",
    "['training hours',fmt((a.training_seconds||0)/3600,2)],['total active hours',fmt((a.elapsed_seconds||0)/3600,2)]")
monitor.HTML=monitor.HTML.replace("$('state').textContent=(s.kind||'Preparing experiment')+' \u00b7 '+(s.utc||'');",
    "$('state').textContent=(s.kind||'Preparing experiment')+' · '+(s.utc||'')+' · '+(a.round||0)+' completed rounds; total active time includes training and evaluation.';")
monitor.HTML=monitor.HTML.replace('<th>Minutes</th></tr></thead><tbody id="rows">',
    '<th>Evaluation minutes</th></tr></thead><tbody id="rows">')
monitor.HTML=monitor.HTML.replace("['teacher','Deeper targets']","['teacher','Query labels']")
monitor.HTML=monitor.HTML.replace('<section><h2>Evaluation results</h2>',
    '<section><h2>Replay and fixed diagnostics</h2><small>Fixed diagnostic labels were saved in round1 and remain excluded from fitting. They are approximate bootstrap targets, not ground truth.</small><div class="plot" id="replayplot"></div><div class="plot" id="fixedplot"></div><p id="reference"></p></section><section><h2>Evaluation results</h2>')
monitor.HTML=monitor.HTML.replace('function draw(){let es=', '''function drawDataDiagnostics(){
 const tr=data.training||[];
 Plotly.react('replayplot',[{name:'Retained PBSs',x:tr.map(xpos),y:tr.map(r=>r.replay_rows),mode:'lines+markers'},
 {name:'New query labels per round',x:tr.map(xpos),y:tr.map(r=>r.teacher?.roots||0),mode:'lines+markers'}],layout('PBS positions'),options);
 Plotly.react('fixedplot',[0,1].map(s=>({name:'P'+(s+1)+' fixed diagnostic',x:tr.map(xpos),y:tr.map(r=>r.fixed_after?.seats?.[s]),mode:'lines+markers'})),layout('RMSE on fixed early labels'),options);
 const ref=data.historical_reference;
 $('reference').textContent=ref?(ref.reference_name||'Historical round49')+': '+interval(ref.balanced_win_percent,ref.balanced_ci95)+' balanced vs the same hybrid74k at4096/refresh4. See the recipe above for initialization details.':'';
}
function draw(){drawDataDiagnostics();let es=''')
monitor.HTML=monitor.HTML.replace("l.shapes=[{type:'line',xref:'paper',x0:0,x1:1,y0:50,y1:50,line:{color:'#94a3b8',dash:'dot'}}];Plotly.react('balanced',b,l,options);",
    "l.shapes=[{type:'line',xref:'paper',x0:0,x1:1,y0:50,y1:50,line:{color:'#94a3b8',dash:'dot'}}];if(data.historical_reference)l.shapes.push({type:'line',xref:'paper',x0:0,x1:1,y0:data.historical_reference.balanced_win_percent,y1:data.historical_reference.balanced_win_percent,line:{color:'#fbbf24',dash:'dash'}});Plotly.react('balanced',b,l,options);")
monitor.HTML=monitor.HTML.replace('<section><h2>Replay and fixed diagnostics</h2>',
    '<section id="research"><h2>9 November: pipeline research</h2><p id="researchstatus"></p><div id="researchfits"></div><small>Frozen-label fitting diagnostics, not playing strength.</small><div id="researchmatches"></div></section><section><h2>Replay and fixed diagnostics</h2>')
monitor.HTML=monitor.HTML.replace('function drawDataDiagnostics(){', '''function drawDataDiagnostics(){
 const rr=data.pipeline_research;
 $('research').style.display=rr?'':'none';
 if(rr){const s=rr.status||{}; $('researchstatus').textContent=[s.utc,s.kind,s.arm,s.step?'step '+s.step:'',s.last!==undefined?'claim '+s.last:'',s.total?s.completed+'/'+s.total+' trajectories':''].filter(Boolean).join(' · ');
 $('researchfits').innerHTML='<table><thead><tr><th>Fit</th><th>Held-out RMSE</th><th>Selected updates</th><th>Seconds</th></tr></thead><tbody>'+(rr.fits||[]).map(r=>'<tr><td>'+r.arm+'</td><td>'+r.fit.rmse.all.toFixed(5)+'</td><td>'+r.fit.selected_step+'</td><td>'+r.fit.seconds.toFixed(1)+'</td></tr>').join('')+'</tbody></table>';
 $('researchmatches').innerHTML='<h3>Frozen-candidate matches against hybrid 74k</h3><table><thead><tr><th>Candidate</th><th>Balanced wins (95% CI)</th><th>Trajectories / seat</th></tr></thead><tbody>'+(rr.matches||[]).map(r=>{const e=r.evaluations.find(e=>e.updates===2);return '<tr><td>'+r.arm+'</td><td>'+interval(e.balanced_win_percent,e.balanced_ci95)+'</td><td>'+e.games_per_seat+'</td></tr>';}).join('')+'</tbody></table>';}
''')

def preparation(result,folder):
    result=weighted.preparation(result,folder)
    try:result['historical_reference']=json.loads((folder/'historical_reference.json').read_text())
    except (OSError,ValueError):pass
    root=folder.parent/'pbs55_pipeline_20261109'
    if root.exists():
        research={}
        for name,file in (('status','status.json'),('fits','fit_screen.json')):
            try:research[name]=json.loads((root/file).read_text())
            except (OSError,ValueError):pass
        for path in root.glob('*/status.json'):
            try:
                status=json.loads(path.read_text())
                if status.get('utc','')>research.get('status',{}).get('utc',''):research['status']=status
            except (OSError,ValueError):pass
        research['matches']=[]
        for path in (root/'matches').glob('*_summary.json'):
            try:research['matches'].append(json.loads(path.read_text()))
            except (OSError,ValueError):pass
        result['pipeline_research']=research
    return result

monitor.transform_result=preparation
if __name__=='__main__':monitor.main()
