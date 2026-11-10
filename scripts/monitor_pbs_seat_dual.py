"""Small read-only dashboard for the two indefinite research branches."""
import argparse,json,time,threading
from datetime import datetime
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from plotly.offline import get_plotlyjs


class RoundProgress:
    """Read newly appended events only; no training or checkpoint access."""
    def __init__(self, path):
        self.path=path;self.offset=0;self.current={};self.lock=threading.Lock()

    def read(self, completed_round):
        with self.lock:
            try:
                with self.path.open('rb') as f:
                    if self.path.stat().st_size<self.offset:self.offset=0;self.current={}
                    f.seek(self.offset)
                    while True:
                        pos=f.tell();line=f.readline()
                        if not line or not line.endswith(b'\n'):break
                        self.offset=f.tell()
                        try:e=json.loads(line)
                        except ValueError:continue
                        kind=e.get('kind')
                        if kind=='collection_start':
                            self.current=dict(round=e['collecting_round'],started=e['utc'],self_play_labels=0,
                                query_labels=0,refreshed_labels=0,query_budget=None,query_pass=0)
                        p=self.current
                        if not p:continue
                        if kind=='collection_opening':p['self_play_labels']+=1
                        elif kind=='collection_group' and e.get('last',68)<68:p['self_play_labels']+=e.get('roots',0)
                        elif kind=='query_label_progress':
                            budget=e.get('budget_seconds')
                            if p['query_budget']!=budget:p['query_pass']+=1;p['query_budget']=budget
                            p['query_labels' if p['query_pass']==1 else 'refreshed_labels']=e.get('completed',0)
                        elif kind=='round_complete':self.current={}
            except OSError:pass
            p=dict(self.current)
            if p.get('round',0)<=completed_round:return {}
            if p:
                p['elapsed_seconds']=max(0,time.time()-datetime.fromisoformat(p['started'].replace('Z','+00:00')).timestamp())
            return p

HTML=r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>5v5 search research</title><script src="/plotly.js"></script><style>
:root{color-scheme:dark}*{box-sizing:border-box}body{background:#0c1421;color:#e2e8f0;font:15px system-ui;margin:28px auto;max-width:1380px;padding:0 20px}h1{font-size:28px;margin:6px 0}h2{font-size:20px;margin:0 0 8px}p{line-height:1.6}.muted,small{color:#a7b7cd}section{background:#142034;border:1px solid #263650;padding:20px;border-radius:12px;margin:18px 0}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}.card{padding:15px;background:#1a2940;border-radius:8px}.card b{display:block;font-size:25px;margin-top:5px}.plot{height:390px}.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}label{display:inline-block;margin-right:22px}button,select{padding:7px;border-radius:6px;border:1px solid #52647a;background:#24364c;color:white}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;text-align:right;border-bottom:1px solid #304259;white-space:nowrap}th:first-child,td:first-child{text-align:left}.scroll{overflow:auto}.status{font-weight:600;color:#67e8c4}pre{white-space:pre-wrap;font-size:13px}.error{color:#fb7185}@media(max-width:850px){.two{grid-template-columns:1fr}.cards{grid-template-columns:1fr 1fr}}
</style></head><body><div class="muted">BLUFF POKER / SIX RANKS / FIVE CARDS EACH</div><h1 id="title">Preparing search research</h1><p class="muted" id="recipe"></p>
<section><div id="state" class="status">Connecting…</div><p id="stage"></p><div class="cards" id="cards"></div><small id="updated"></small><pre id="error" class="error"></pre></section>
<label>X axis <select id="axis"><option value="time">Training hours</option><option value="round">Completed learning rounds</option><option value="targets">New labelled PBS positions</option></select></label><label><input type="checkbox" id="logx"> Log X</label><button id="reset">Reset all zoom</button><p class="muted">Drag to zoom; scroll to zoom; Shift + drag to pan; double-click to reset. Axes and gridlines update with the visible range.</p>
<section><h2>Playing strength against frozen hybrid 74k</h2><p class="muted">These are win rates, not exploitability. Each point uses independent public trajectories with private hands integrated. Whiskers are 95% sampling intervals. Balanced is the mean of P1 and P2; 50% is parity across seats.</p><div id="wins" class="plot"></div><div class="scroll"><table><thead><tr><th>Round / evaluation</th><th>Trajectories per seat</th><th>P1 win [95% CI]</th><th>P2 win [95% CI]</th><th>Balanced [95% CI]</th><th>Evaluation minutes</th></tr></thead><tbody id="scores"></tbody></table></div></section>
<div class="two"><section><h2>Value network fitting</h2><p class="muted">Before and after fitting on held-out bootstrap targets. Targets change between rounds; this is a fitting diagnostic.</p><div id="fit" class="plot"></div></section><section><h2>Time spent per learning round</h2><p class="muted">Actual GPU-work wall time, including query-label searches. Evaluation time is shown separately above.</p><div id="timing" class="plot"></div></section></div>
<section><h2>Data collected</h2><p class="muted">Fresh self-play positions and internal-query positions labelled by additional search. Replay is capped at 200,000 positions.</p><div id="data" class="plot"></div></section>
<details><summary>Active recipe and storage</summary><pre id="config"></pre></details><script>
let data={},revision=0;const $=id=>document.getElementById(id),fmt=(v,d=2)=>Number.isFinite(v)?v.toLocaleString(undefined,{maximumFractionDigits:d,minimumFractionDigits:d}):'—';
const plots=['wins','fit','timing','data'];const options={responsive:true,scrollZoom:true,displaylogo:false,modeBarButtonsToRemove:['lasso2d','select2d']};
function xp(r){return $('axis').value==='round'?r.round:$('axis').value==='targets'?r.cumulative_targets:r.training_seconds/3600}
function layout(y){let xname=$('axis').selectedOptions[0].text;return {paper_bgcolor:'#142034',plot_bgcolor:'#142034',font:{color:'#dbe6f5',family:'system-ui',size:12},margin:{l:72,r:18,t:18,b:65},height:390,hovermode:'closest',dragmode:'zoom',uirevision:$('axis').value+$('logx').checked+revision,legend:{orientation:'h',y:1.12},xaxis:{title:{text:xname,standoff:14},type:$('logx').checked?'log':'linear',tickmode:'auto',nticks:7,showgrid:true,gridcolor:'#38506a',minor:{showgrid:true,gridcolor:'#20334a'},zeroline:false,automargin:true},yaxis:{title:{text:y,standoff:12},tickmode:'auto',nticks:7,showgrid:true,gridcolor:'#38506a',minor:{showgrid:true,gridcolor:'#20334a'},zeroline:false,automargin:true}}}
function interval(v,ci){return fmt(v)+'% ['+(ci||[]).map(x=>fmt(x)).join(', ')+']'}
function error(rows,get){let a=rows.map(get);return{type:'data',symmetric:false,array:a.map(([v,c])=>c[1]-v),arrayminus:a.map(([v,c])=>v-c[0]),thickness:1.2,width:4}}
function draw(){let c=data.config||{},a=data.active||{},s=data.status||{},rs=data.training||[],es=[...(data.evaluations||[])];let live=data.live;
 if(live?.seats?.length&&!es.some(e=>e.round===live.round&&e.label===live.label))es.push({...live,partial:true});
 $('title').textContent=c.arm==='A'?'A · Shared deeper opening and adaptive search':c.arm==='B'?'B · Two-ply search with modified CFR-AVG':'Preparing search research';
 $('recipe').textContent=(c.arm==='A'?'Four-ply shared opening; deeper later blocks where affordable.':'Two-ply local solves; average-belief leaf queries and handoff.')+' Fixed P1/P2 network outputs · no square-root inputs · exact CALL plus learned residual · runs until paused.';
 const progress=data.in_progress||{},query=s.kind==='query_label_progress',refreshOld=query&&progress.query_pass>1;
 $('state').textContent=(progress.round?'Round '+progress.round+' · ':'')+(refreshOld?'Refreshing older labels':(s.kind||'Waiting for runner').replaceAll('_',' '));
 const age=(data.server_time-Date.parse(s.utc)/1000),skew=(Date.now()/1000-data.server_time)/60;
 $('updated').textContent='Last worker event: '+(Number.isFinite(age)?fmt(Math.max(0,age),0)+' seconds ago':'—')+(Math.abs(skew)>2?' · VM clock differs by '+fmt(Math.abs(skew),1)+' minutes':'')+' · dashboard fetched '+new Date().toLocaleTimeString();
 let stage=[];if(progress.round)stage.push('Current round elapsed: '+fmt(progress.elapsed_seconds/60,1)+' min');else if(s.collecting_round)stage.push('Collecting round '+s.collecting_round);if(s.depth)stage.push('Depth '+s.depth);if(s.update)stage.push('CFR update '+s.update+' / '+s.updates);if(s.last!=null)stage.push('Latest claim '+(s.last+1));if(s.step)stage.push('Fit update '+s.step+(s.total!=null?' / '+s.total:''));if(query){stage.push((refreshOld?'Older labels refreshed: ':'Query labels completed: ')+fmt(s.completed,0));stage.push('Stage time: '+fmt(s.seconds/60,1)+' / '+fmt(s.budget_seconds/60,1)+' min budget')}else if(s.completed!=null)stage.push('Evaluation trajectories: '+fmt(s.completed,0)+(s.total!=null?' / '+fmt(s.total,0):''));if(s.completed_per_seat)stage.push('Evaluation: '+s.completed_per_seat+' / '+s.total_per_seat+' per seat');if(progress.round)stage.push('This round: '+fmt(progress.self_play_labels,0)+' self-play + '+fmt(progress.query_labels,0)+' new query labels');$('stage').textContent=stage.join(' · ');
 const liveLabels=(a.targets||0)+(progress.self_play_labels||0)+(progress.query_labels||0),trainingTime=(a.training_seconds||0)+(progress.elapsed_seconds||0);
 $('cards').innerHTML=[['Completed rounds',a.round||0],['New labels (incl. in progress)',fmt(liveLabels,0)],['Training hours (incl. current round)',fmt(trainingTime/3600)],['Evaluation share (completed work)',fmt(100*(a.evaluation_seconds||0)/Math.max(1,(a.training_seconds||0)+(a.evaluation_seconds||0)),1)+'%']].map(([k,v])=>'<div class="card">'+k+'<b>'+v+'</b></div>').join('');$('error').textContent=s.error||'';
 const colors=['#6eb8ff','#fbad62','#67e8c4'];let l=layout('Win rate versus hybrid 74k (%)');l.shapes=[{type:'line',xref:'paper',x0:0,x1:1,y0:50,y1:50,line:{color:'#8496b0',dash:'dot'}}];
 Plotly.react('wins',[0,1,2].map(i=>({name:i===2?'Balanced':'P'+(i+1),x:es.map(xp),y:es.map(e=>i===2?e.balanced_win_percent:e.seats[i].win_percent),mode:'lines+markers',line:{color:colors[i]},marker:{size:8,symbol:es.map(e=>e.partial?'circle-open':'circle')},text:es.map(e=>'Round '+e.round+' · '+e.label+(e.partial?' (in progress)':'')+'<br>'+e.games_per_seat+' trajectories per seat'),hovertemplate:'%{text}<br>%{y:.3f}%<extra>%{fullData.name}</extra>',error_y:error(es,e=>i===2?[e.balanced_win_percent,e.balanced_ci95]:[e.seats[i].win_percent,e.seats[i].ci95])})),l,options);
 $('scores').innerHTML=es.slice().reverse().map(e=>'<tr><td>'+e.round+' / '+e.label+(e.partial?' (partial)':'')+'</td><td>'+e.games_per_seat+'</td>'+e.seats.map(s=>'<td>'+interval(s.win_percent,s.ci95)+'</td>').join('')+'<td>'+interval(e.balanced_win_percent,e.balanced_ci95)+'</td><td>'+fmt(e.seconds/60,1)+'</td></tr>').join('');
 Plotly.react('fit',[['Before fitting','initial_rmse','#91a4bd'],['Selected fit','rmse','#67e8c4']].map(([name,key,color])=>({name,x:rs.map(xp),y:rs.map(r=>r.fit[key].all),mode:'lines+markers',line:{color}})),layout('Belief-weighted held-out RMSE (signed utility)'),options);
 let tl=layout('Minutes per completed learning round');tl.barmode='stack';Plotly.react('timing',[['Self-play',r=>r.collection.seconds,'#6eb8ff'],['Query labels',r=>r.teacher.seconds,'#fbad62'],['Old-label refresh',r=>r.teacher.old_refresh.seconds,'#c4a4ff'],['Fitting',r=>r.fit.seconds,'#67e8c4']].map(([name,get,color])=>({type:'bar',name,x:rs.map(xp),y:rs.map(r=>get(r)/60),marker:{color}})),tl,options);
 Plotly.react('data',[['Self-play',r=>r.collection.targets,'#6eb8ff'],['Query labels',r=>r.teacher.roots,'#fbad62']].map(([name,get,color])=>({name,x:rs.map(xp),y:rs.map(get),mode:'lines+markers',line:{color}})),layout('New labelled PBS positions per round'),options);$('config').textContent=JSON.stringify(c,null,2);
}
async function refresh(){try{let r=await fetch('/data',{cache:'no-store'});if(!r.ok)throw Error(r.status);data=await r.json();draw()}catch(e){$('state').textContent='Dashboard connection error: '+e.message}finally{setTimeout(refresh,10000)}}
$('axis').onchange=draw;$('logx').onchange=draw;$('reset').onclick=()=>{revision++;draw()};refresh();
</script></body></html>'''

def main():
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--port',type=int,required=True);a=p.parse_args();folder=Path(a.out);js=get_plotlyjs().encode();progress=RoundProgress(folder/'events.jsonl')
    def load(name):
        try:return json.loads((folder/name).read_text())
        except (OSError,ValueError):return {}
    from scripts.pbs_rollout_control_dashboard import attach,read as read_evaluation_research
    page=attach(HTML)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/plotly.js':body=js;kind='application/javascript'
            elif self.path=='/data':
                s=load('summary.json');s.update(config=load('config.json'),status=load('status.json'),live=load('evaluation_progress.json'),server_time=time.time())
                s['in_progress']=progress.read(s.get('active',{}).get('round',0))
                s['evaluation_research']=read_evaluation_research(folder)
                body=json.dumps(s).encode();kind='application/json'
            else:body=page.encode();kind='text/html; charset=utf-8'
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','public, max-age=86400' if self.path=='/plotly.js' else 'no-store');self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('0.0.0.0',a.port),Handler).serve_forever()

if __name__=='__main__':main()
