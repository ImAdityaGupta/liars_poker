"""Focused interactive monitor for the two cold depth experiments."""
import sys,json,time,argparse,gzip,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from plotly.offline import get_plotlyjs
from scripts.monitor_pbs_seat_dual import HTML,RoundProgress
from scripts.pbs_evaluation_eta import EvaluationEvents,evaluation_forecast

PAGE=HTML.replace('Replay is capped at 200,000 positions.','Replay is capped at 100,000 positions.').replace(
    "$('config').textContent=JSON.stringify(c,null,2);",
    "$('config').textContent=JSON.stringify(c,null,2);$('title').textContent=c.title;$('recipe').textContent=c.description+' Search: '+c.depth_schedule+'. Updates: '+(c.update_schedule||c.ordinary_updates);"+
    "if(s.kind==='broad_search')$('stage').textContent='Shared opening: '+s.update+' / '+s.updates+' CFR updates · '+fmt(s.seconds/60,1)+' min';")

DIAGNOSTIC=r'''<section id="openingDiagnostic" style="display:none"><h2>Frozen-network opening-budget diagnostic</h2>
<p id="openingStatus"></p><p class="muted">Only opening updates change: 512 / 2,048 / 4,096. Later search is unchanged. Paired public trajectories; linear private-iterate sampling and matching average-belief handoff. Training resumes automatically.</p>
<div id="openingPlot" class="plot"></div><div class="scroll"><table><thead><tr><th>Opening updates</th><th>P1 win [95% CI]</th><th>P2 win [95% CI]</th><th>Balanced [95% CI]</th><th>Paired gain vs512 [95% CI], pp</th></tr></thead><tbody id="openingScores"></tbody></table></div>
<div id="allNodesDiagnostic" style="display:none"><h3>Queued follow-up: 4,096 updates throughout</h3><p id="allNodesStatus"></p><p class="muted">Same frozen network, depth schedule and paired trajectories. Opening and every later local solve now use 4,096 updates. Training resumes after this follow-up.</p><div id="allNodesScores"></div></div></section>'''
PAGE=PAGE.replace('<label>X axis',DIAGNOSTIC+'<label>X axis')
DIAGNOSTIC_JS=r'''
function drawOpeningDiagnostic(){
 const d=data.opening_diagnostic;if(!d)return;$('openingDiagnostic').style.display='block';
 const s=d.status||{},m=d.manifest||{},r=d.results||{},es=r.evaluations||[];
 let msg=(s.kind||'Queued').replaceAll('_',' ');
 if(m.round)msg+=' · frozen A round '+m.round;
 if(s.update)msg+=' · shared opening '+s.update+' / '+s.updates+' updates';
 if(s.completed!=null)msg+=' · '+s.completed+' / '+s.total+' trajectories complete';
 if(s.seconds!=null)msg+=' · '+fmt(s.seconds/60,1)+' minutes';
 if(s.error)msg+=' · '+s.error;
 $('openingStatus').textContent=msg;
 if(!r.complete&&s.kind!=='failed'){$('state').textContent='Opening-budget diagnostic';$('stage').textContent=msg;}
 let l=layout('Balanced win rate vs hybrid74k (%)');l.xaxis.title.text='Opening CFR+ updates';l.xaxis.type='linear';l.xaxis.tickmode='array';l.xaxis.tickvals=[512,2048,4096];l.uirevision='opening-budget'+revision;
 Plotly.react('openingPlot',[{name:'Balanced wins',x:es.map(e=>e.updates),y:es.map(e=>e.balanced_win_percent),mode:'lines+markers',line:{color:'#67e8c4'},error_y:error(es,e=>[e.balanced_win_percent,e.balanced_ci95])}],l,options);
 $('openingScores').innerHTML=es.map(e=>{let p=(r.paired||[]).find(p=>p.candidate_updates===e.updates&&p.baseline_updates===512);return '<tr><td>'+e.updates+'</td>'+e.seats.map(s=>'<td>'+interval(s.win_percent,s.ci95)+'</td>').join('')+'<td>'+interval(e.balanced_win_percent,e.balanced_ci95)+'</td><td>'+(p?fmt(p.balanced_delta_pp,3)+' ['+p.balanced_ci95.map(v=>fmt(v,3)).join(', ')+']':'Reference')+'</td></tr>'}).join('');
 const f=data.all_nodes_diagnostic;if(f){
  $('allNodesDiagnostic').style.display='block';const fs=f.status||{},fr=f.results||{},fp=f.partial||{};
  let text=(fs.kind||'queued').replaceAll('_',' ');
  if(fs.update)text+=' · '+fs.update+' / '+fs.updates+' updates';
  if(fs.last!=null)text+=' · latest claim '+(fs.last+1);
  if(fs.completed!=null)text+=' · '+fs.completed+' / '+fs.total+' trajectories';
  if(fs.seconds!=null)text+=' · '+fmt(fs.seconds/60,1)+' minutes';
  if(fs.error)text+=' · '+fs.error;
  $('allNodesStatus').textContent=text;
  if(r.complete&&!fr.complete&&fs.kind!=='failed'){$('state').textContent='4,096 throughout diagnostic';$('stage').textContent=text;}
  const fe=fr.evaluation||fp.evaluation;
  if(fe){let lines=['<b>'+(fr.complete?'Final':'Partial')+' · '+fe.games_per_seat+' trajectories per seat</b>',...fe.seats.map((s,i)=>'P'+(i+1)+': '+interval(s.win_percent,s.ci95)),'Balanced: '+interval(fe.balanced_win_percent,fe.balanced_ci95)];
   for(const p of fr.paired||[])lines.push('Gain vs '+p.baseline_label+': '+fmt(p.balanced_delta_pp,3)+' pp ['+p.balanced_ci95.map(v=>fmt(v,3)).join(', ')+']');
   $('allNodesScores').innerHTML=lines.join('<br>');
  }
 }
}
const trainingDraw=draw;draw=function(){trainingDraw();drawOpeningDiagnostic();};
'''
PAGE=PAGE.replace('async function refresh()',DIAGNOSTIC_JS+'async function refresh()')

PAIRWISE=r'''<section id="pairwise" style="display:none"><h2>Frozen five-policy evaluation queue</h2>
<p id="pairwiseState"></p><p class="muted">A11, B5, legacy B30, hybrid74k and hybrid152k. Policies stay frozen. 4,096 cheap scoring rollouts; independent private search draws. Training resumes automatically after this GPU's queue.</p>
<div class="scroll"><table><thead><tr><th>Agent / opponent</th><th>P1 wins [95% CI]</th><th>P2 wins [95% CI]</th><th>Balanced wins [95% CI]</th><th>Trajectories per seat</th></tr></thead><tbody id="pairwiseScores"></tbody></table></div>
<p class="muted">These are fixed-opponent win rates, not exploitability. New independent data are shown here; historical pools remain separate until final aggregation. The other GPU has its own queue.</p></section>'''
PAGE=PAGE.replace('<label>X axis',PAIRWISE+'<label>X axis')
PAIRWISE_JS=r'''
function drawPairwise(){
 const d=data.pairwise;if(!d)return;$('pairwise').style.display='block';
 const s=d.status||{},v=d.supervisor||{},r=d.results||{};
 let text=(v.kind||'queued').replaceAll('_',' ');
 if(v.kind==='evaluating'){
  text+=' · '+(s.kind||'').replaceAll('_',' ');
  if(s.agent!=null)text+=' · agent '+s.agent;
  if(s.pass_number)text+=' · opening pass '+s.pass_number;
  if(s.update)text+=' · '+s.update+' / '+s.updates+' CFR updates';
  if(s.completed!=null)text+=' · '+s.completed+' / '+s.total+' trajectories';
  if(s.last!=null)text+=' · latest claim '+(s.last+1);
  if(s.seconds!=null)text+=' · '+fmt(s.seconds/60,1)+' min';
 }
 if(v.error)text+=' · Evaluation stopped with an error; see supervisor log. Training was queued to resume.';
 $('pairwiseState').textContent=text;
 if(v.kind==='evaluating'){
  $('state').textContent='Frozen pairwise evaluation';$('stage').textContent=text;
  const age=data.server_time-Date.parse(s.utc)/1000,skew=(Date.now()/1000-data.server_time)/60;
  $('updated').textContent='Last evaluation event: '+(Number.isFinite(age)?fmt(Math.max(0,age),0)+' seconds ago':'waiting for first event')+
   ' · training paused'+(v.paused_round!=null?' at round '+v.paused_round:'')+
   (Math.abs(skew)>2?' · VM clock differs by '+fmt(Math.abs(skew),1)+' minutes':'')+
   ' · dashboard fetched '+new Date().toLocaleTimeString();
 }
 let lines=[];
 const tasks=[...(r.historical||[]),...(r.tasks||[])];
 if(d.partial&&!tasks.some(t=>t.task===d.partial.task))tasks.push(d.partial);
 for(const task of tasks){
  for(const q of task.comparisons||[task]){
   const e=q.estimates?(q.estimates.combined_4096||q.estimates.combined_1024):q;
   if(!e.seats)continue;
   const op=q.opponent||task.opponents||task.opponent;
   lines.push('<tr><td>'+task.agent+' / '+op+(task.partial?' (partial)':task.historical?' (historical)':'')+'</td>'+e.seats.map(z=>'<td>'+interval(z.win_percent,z.ci95)+'</td>').join('')+'<td>'+interval(e.balanced_win_percent,e.balanced_ci95)+'</td><td>'+e.seats[0].games+'</td></tr>');
   if(q.pooled_descriptive_1024){const p=q.pooled_descriptive_1024;lines.push('<tr><td>'+task.agent+' / '+op+' (historical + new; descriptive)</td>'+p.seats.map(z=>'<td>'+interval(z.win_percent,z.ci95)+'</td>').join('')+'<td>'+interval(p.balanced_win_percent,p.balanced_ci95)+'</td><td>'+p.seats[0].games+'</td></tr>');}
  }
 }
 $('pairwiseScores').innerHTML=lines.join('');
}
const prePairwiseDraw=draw;draw=function(){prePairwiseDraw();drawPairwise();};
'''
PAGE=PAGE.replace('async function refresh()',PAIRWISE_JS+'async function refresh()')

ETA=r'''<div id="nextEval" style="border-left:3px solid #67e8c4;background:#1a2940;padding:14px 18px;margin:16px 0;border-radius:6px" aria-live="polite">
<div class="muted">NEXT GRAPH POINT · ESTIMATE</div><div id="nextEvalTime" style="font-size:23px;font-weight:650;margin:5px 0">Calculating timing…</div>
<div id="nextEvalDetail"></div><small id="nextEvalBasis"></small></div>'''
PAGE=PAGE.replace('<div class="cards" id="cards">',ETA+'<div class="cards" id="cards">')
ETA_JS=r'''
function drawNextEvaluation(){
 const e=data.next_evaluation||{},detail=$('nextEvalDetail'),basis=$('nextEvalBasis');
 detail.textContent='';basis.textContent='';
 if(e.point_seconds==null){$('nextEvalTime').textContent=e.reason||'Collecting timing history';return;}
 const minutes=s=>Math.max(1,Math.round(s/60)),clock=s=>new Date(Date.now()+s*1000).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});
 const range=e.point_range_seconds||[e.point_seconds,e.point_seconds];
 $('nextEvalTime').textContent='About '+minutes(e.point_seconds)+' min · around '+clock(e.point_seconds)+' local · round '+e.round;
 detail.textContent=(e.state==='evaluating'?'Evaluation is running.':
  'Evaluation starts in about '+minutes(e.start_seconds)+' min ('+clock(e.start_seconds)+' local), then takes about '+minutes(e.evaluation_seconds)+' min.')+
  ' Expected graph-point window: '+minutes(range[0])+'–'+minutes(range[1])+' min from now.';
 basis.textContent='Timing guide, not a confidence interval. Based on recent '+e.timing_rounds+' learning rounds and evaluation durations. '+
  (e.state==='training'?'Evaluations start at round boundaries after at least '+Math.round(e.gate_seconds/60)+' training minutes since the previous eval. ':'')+
  (e.possible_rounds?.length>1?'Depending on round length, the next point may be round '+e.possible_rounds.join(' or ')+'. ':'')+
  (e.overdue?'This evaluation is taking longer than the recent typical duration.':'');
}
const preEtaDraw=draw;draw=function(){preEtaDraw();drawNextEvaluation();};
'''
PAGE=PAGE.replace('async function refresh()',ETA_JS+'async function refresh()')

BEHAVIOUR=r'''<section><h2>Opening moves · exact probabilities</h2><p id="openingBehaviourState" class="muted"></p>
<div class="scroll"><table><thead><tr><th>Model round</th><th>Captured during</th><th>High card</th><th>Pair</th><th>Two pair</th><th>Trips</th><th>Full house</th><th>Quads</th></tr></thead><tbody id="openingBehaviourRows"></tbody></table></div>
<p class="muted">Deal-weighted first action, averaged over all 4,096 search iterates. Saved from searches already performed by training/evaluation; no extra games. Collection uses the previous fitted model. These probabilities have no trajectory-sampling CI.</p></section>'''
PAGE=PAGE.replace('<section><h2>Playing strength',BEHAVIOUR+'<section><h2>Playing strength')
BEHAVIOUR_JS=r'''
function drawOpeningBehaviour(){
 const records=data.opening_behaviour||[],reload=data.reporting_reload||{};
 $('openingBehaviourState').textContent=records.length?'Latest saved opening mixtures; full hand/action tables are retained.':
  reload.kind==='waiting_for_round_boundary'?'Reporting update queued after the current round; training resumes automatically. No additional solves.':'Waiting for the first opening search with reporting enabled.';
 $('openingBehaviourRows').innerHTML=records.slice().reverse().map(r=>'<tr><td>'+r.model_round+'</td><td>'+r.phase+'</td>'+['RankHigh','Pair','TwoPair','Trips','FullHouse','Quads'].map(k=>'<td>'+fmt(r.category_percent[k],3)+'%</td>').join('')+'</tr>').join('');
}
const preBehaviourDraw=draw;draw=function(){preBehaviourDraw();drawOpeningBehaviour();};
'''
PAGE=PAGE.replace('async function refresh()',BEHAVIOUR_JS+'async function refresh()')

def render_page(config):
    suffix='152k' if config.get('opponent_tag')=='showdown_5v5_152000' else '74k'
    return PAGE.replace('hybrid 74k','hybrid '+suffix).replace('hybrid74k','hybrid'+suffix).replace(
        'Replay is capped at 100,000 positions.',f"Replay is capped at {config.get('replay_capacity',100000):,} positions.")


def main(a):
    out=Path(a.out);progress=RoundProgress(out/'events.jsonl');js=get_plotlyjs().encode()
    evaluation_events=EvaluationEvents(out/'events.jsonl')
    js_gzip=gzip.compress(js,compresslevel=6,mtime=0)
    js_etag='"'+hashlib.sha256(js).hexdigest()+'"'
    def read(name):
        try:return json.loads((out/name).read_text())
        except (ValueError,OSError):return {}
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            compressed=False
            if self.path=='/plotly.js':
                if self.headers.get('If-None-Match')==js_etag:
                    self.send_response(304);self.send_header('ETag',js_etag)
                    self.send_header('Cache-Control','public,max-age=86400');self.end_headers();return
                compressed='gzip' in self.headers.get('Accept-Encoding','').lower()
                body=js_gzip if compressed else js;kind='application/javascript'
            elif self.path=='/data':
                data=read('summary.json');data.update(config=read('config.json'),status=read('status.json'),
                    live=read('evaluation_progress.json'),server_time=time.time())
                data['in_progress']=progress.read(data.get('active',{}).get('round',0));body=json.dumps(data).encode();kind='application/json'
                pointer=out/'opening_diagnostic_path.txt'
                if pointer.exists():
                    folder=Path(pointer.read_text().strip());diag={}
                    for key in ('status','manifest','results'):
                        try:diag[key]=json.loads((folder/(key+'.json')).read_text())
                        except (OSError,ValueError):pass
                    data['opening_diagnostic']=diag;body=json.dumps(data).encode()
                pointer=out/'all_nodes_diagnostic_path.txt'
                if pointer.exists():
                    folder=Path(pointer.read_text().strip());diag={}
                    for key in ('status','manifest','results','partial'):
                        try:diag[key]=json.loads((folder/(key+'.json')).read_text())
                        except (OSError,ValueError):pass
                    data['all_nodes_diagnostic']=diag;body=json.dumps(data).encode()
                pointer=out/'pairwise_diagnostic_path.txt'
                if pointer.exists():
                    folder=Path(pointer.read_text().strip());diag={}
                    for key in ('status','supervisor','results','queue'):
                        try:diag[key]=json.loads((folder/(key+'.json')).read_text())
                        except (OSError,ValueError):pass
                    if diag.get('status',{}).get('task'):
                        try:diag['partial']=json.loads((folder/(diag['status']['task']+'_partial.json')).read_text())
                        except (OSError,ValueError):pass
                    data['pairwise']=diag;body=json.dumps(data).encode()
                data['reporting_reload']=read('opening_telemetry_reload/supervisor.json')
                data['pause_requested']=(out/'PAUSE').exists() and data['reporting_reload'].get('kind')!='waiting_for_round_boundary'
                openings={}
                for path in sorted((out/'opening_behaviour').glob('r*.json')):
                    try:
                        row=json.loads(path.read_text())
                        openings[row['model_round']]=row  # evaluation follows collection alphabetically
                    except (OSError,ValueError,KeyError):pass
                data['opening_behaviour']=[openings[r] for r in sorted(openings)[-12:]]
                data['next_evaluation']=evaluation_forecast(data,evaluation_events.read())
                body=json.dumps(data).encode()
            else:body=render_page(read('config.json')).encode();kind='text/html; charset=utf-8'
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)))
            if self.path=='/plotly.js':
                self.send_header('ETag',js_etag);self.send_header('Vary','Accept-Encoding')
            if compressed:self.send_header('Content-Encoding','gzip')
            self.send_header('Cache-Control','public,max-age=86400' if self.path=='/plotly.js' else 'no-store');self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('0.0.0.0',a.port),Handler).serve_forever()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--port',type=int,required=True);main(p.parse_args())
