"""Optional evaluation-research panel for the existing B dashboard."""
PANEL='''<section id="rollouteval" hidden><h2>Frozen-policy evaluation: rollout controls</h2><p class="muted">B training is paused. Every method scores the same games against hybrid74k. Coefficients use pilot data; confidence intervals use independent confirmation. These are match win rates, not exploitability.</p><p id="rolloutstage"></p><div class="scroll"><table><thead><tr><th>Scoring method</th><th>P1 win [95% CI]</th><th>P2 win [95% CI]</th><th>Balanced [95% CI]</th><th>CI half-width</th><th>Variance reduction</th></tr></thead><tbody id="rolloutrows"></tbody></table></div><div id="rolloutplot" class="plot"></div></section>'''

JS='''
 const er=data.evaluation_research;
 $('rollouteval').hidden=!er;
 if(er){
  const rr=er.results||{},ss=er.status||{},mm=er.manifest||{};
  $('rolloutstage').textContent='Frozen B round '+(mm.round??'pending')+' | '+(ss.stage?ss.stage+' | ':'')+(ss.kind||'waiting').replaceAll('_',' ')+(ss.pool?' | pool '+ss.pool+'/'+ss.pools:'')+(ss.last!=null?' | latest claim '+(ss.last+1):'')+' | confirmation '+(rr.confirmation_games_per_seat||0)+'/512 trajectories per seat'+(ss.error?' | '+ss.error:'');
  const entries=Object.entries(rr.confirmation||{});
  $('rolloutrows').innerHTML=entries.map(([name,r])=>'<tr><td>'+name.replaceAll('_',' ')+'</td>'+r.seats.map(s=>'<td>'+interval(s.win_percent,s.ci95)+'</td>').join('')+'<td>'+interval(r.balanced_win_percent,r.balanced_ci95)+'</td><td>±'+fmt(r.balanced_half_width_pp,3)+' pp</td><td>'+fmt(r.variance_ratio_vs_existing,2)+'×</td></tr>').join('');
  if(!entries.length)$('rolloutrows').innerHTML='<tr><td colspan="6">Pilot coefficients are being calibrated. Independent confidence intervals follow.</td></tr>';
  let el=layout('Balanced win rate vs hybrid74k (%)');el.xaxis={title:{text:'Scoring estimator'},type:'category',tickangle:-20,automargin:true};el.margin.b=100;el.uirevision='rollout-controls'+revision;
  Plotly.react('rolloutplot',[{type:'scatter',mode:'markers',name:'Independent confirmation',x:entries.map(x=>x[0]),y:entries.map(x=>x[1].balanced_win_percent),error_y:{type:'data',array:entries.map(x=>x[1].balanced_half_width_pp)},marker:{size:9,color:'#67e8c4'}}],el,options);
 }
'''


def attach(html):
    return html.replace('<section><h2>Playing strength against frozen hybrid 74k</h2>',PANEL+'<section><h2>Playing strength against frozen hybrid 74k</h2>').replace(
        ' const progress=data.in_progress||{}',JS+'\n const progress=data.in_progress||{}')


def read(folder):
    import json
    experiment=folder.parent/'pbs55_rollout_controls_20261110'
    if folder.name!='pbs55_seat_B_20261110' or not experiment.exists():return None
    result={}
    for name in ('results','status','manifest'):
        try:result[name]=json.loads((experiment/f'{name}.json').read_text())
        except (OSError,ValueError):result[name]={}
    return result
