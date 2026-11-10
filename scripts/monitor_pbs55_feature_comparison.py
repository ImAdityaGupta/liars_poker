"""Existing research dashboard with warm/cold learning curves on shared axes."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import monitor_pbs55_fresh_data as fresh

monitor=fresh.monitor
monitor.HTML=monitor.HTML.replace('5v5 PBS: fresh data and query learning',
    '5v5 PBS: cold-candidate continuation')
monitor.HTML=monitor.HTML.replace('<section><h2>Head-to-head performance</h2>',
    '''<section><h2>Cold versus warm continuation</h2><p id="comparisonstate"></p>
<small>Same learning recipe and original replay. Each curve starts its own learning clock. Cold uses the saved CALL-residual head; warm uses its transferred bounded head. This compares candidates, not initialization alone. Points at round zero reuse the completed frozen-model screen.</small>
<div class="plot" id="comparewins"></div><div class="plot" id="compareloss"></div>
<table><thead><tr><th>Candidate / latest check</th><th>Trajectories / seat</th><th>P1 win [95% CI]</th><th>P2 win [95% CI]</th><th>Balanced win [95% CI]</th></tr></thead><tbody id="comparerows"></tbody></table>
</section><section><h2>Active cold branch: head-to-head performance</h2>''')
monitor.HTML=monitor.HTML.replace('function draw(){drawDataDiagnostics();let es=', '''function drawComparison(){
 const arms=data.feature_comparison||[],colors=['#38bdf8','#f59e0b'];
 $('comparisonstate').textContent=arms.map(a=>a.name+': '+(a.status?.kind||'queued')+'; '+(a.active?.round||0)+' completed rounds').join(' | ');
 const l=layout('Balanced win rate vs hybrid 74k (%)');
 l.shapes=[{type:'line',xref:'paper',x0:0,x1:1,y0:50,y1:50,line:{color:'#94a3b8',dash:'dot'}}];
 Plotly.react('comparewins',arms.map((a,i)=>{const r=a.evaluations||[];return {name:a.name,x:r.map(xpos),y:r.map(e=>e.balanced_win_percent),mode:'lines+markers',line:{color:colors[i]},text:r.map(e=>'round '+e.round+' / '+e.label),error_y:error(r,e=>[e.balanced_win_percent,e.balanced_ci95])};}),l,options);
 Plotly.react('compareloss',arms.map((a,i)=>({name:a.name,x:(a.training||[]).map(xpos),y:(a.training||[]).map(r=>r.fit.rmse.all),mode:'lines+markers',line:{color:colors[i]}})),layout("Held-out RMSE on each branch's changing labels"),options);
 $('comparerows').innerHTML=arms.map(a=>{const e=(a.evaluations||[]).slice(-1)[0];return e?'<tr><td>'+a.name+' / '+e.round+' '+e.label+'</td><td>'+e.games_per_seat+'</td>'+e.seats.map(s=>'<td>'+interval(s.win_percent,s.ci95)+'</td>').join('')+'<td>'+interval(e.balanced_win_percent,e.balanced_ci95)+'</td></tr>':'';}).join('');
}
function draw(){drawComparison();drawDataDiagnostics();let es=''')


def load(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}


def preparation(result,folder):
    result=fresh.preparation(result,folder)
    arms=[]
    for name,path,model in [('Cold residual',folder,'cold_all_residual'),
            ('Warm transfer',folder.parent/'pbs55_call_features_20261109','warm_all')]:
        s=load(path/'summary.json');s['name']=name;s['status']=load(path/'status.json')
        s['evaluations']=list(s.get('evaluations',[]))
        initial=load(folder.parent/'pbs55_pipeline_20261109/matches'/f'{model}_summary.json')
        baseline=next((e for e in initial.get('evaluations',[]) if e['updates']==2),None)
        if baseline:
            baseline=dict(baseline,round=0,training_seconds=0,cumulative_targets=0,
                updates=4096,label='frozen fit, before fresh learning')
            s['evaluations'].insert(0,baseline)
        arms.append(s)
    result['feature_comparison']=arms
    return result


monitor.transform_result=preparation
if __name__=='__main__':monitor.main()
