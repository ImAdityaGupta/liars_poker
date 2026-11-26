"""Show the affordable-attacker study separately from preserved own-D1 scores."""
import argparse,json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from plotly.offline import get_plotlyjs
from scripts.monitor_pbs_general_d1 import PAGE as OLD_PAGE

CARD='''<div class="card"><h1>Affordable attacker study</h1>
<p id="studyjobs"></p><p>The original expensive own-D1 worker is paused with its state retained.</p>
<p><b>New screening protocol:</b> P1 faces a pure attacker using the exact opening and a cheap 64-update reply model. P2 faces an exactly scored optimized two-decision opening attack, followed by CALL. This is a legal restricted attack diagnostic, not the original own-D1 score.</p>
<table><thead><tr><th>Defender</th><th>P1 wins [95% CI]</th><th>P2 wins, exact restricted attack</th><th>Combined screening gap [95% CI]</th></tr></thead><tbody id="studytable"></tbody></table>
<p id="refined"></p>
<p class="muted">P1 uses joint-hand integration, action controls and an exact-mean opening control. Intervals describe scoring noise; they do not quantify attacker weakness. Small cohorts remain exploratory. Hybrid's separate full-D1 reference is about 4.92%; the matched cheap-model calibration is shown here when ready.</p>
<div id="studyplot" class="plot"></div><pre id="studyinfo"></pre></div>'''
JS='''function study(d){if(!d)return;const f=x=>(100*x).toFixed(2),s=x=>!x?'Pending':x.n<8?f(x.mean)+'% · n='+x.n+' (early pilot; CI pending)':f(x.mean)+'% ['+x.ci95.map(f).join(', ')+'] · n='+x.n;let traces=[];
$('studyjobs').textContent=d.jobs.join(' | ')||'No active study worker';
$('studytable').innerHTML=['hybrid152k','GSG','A011','HALF0'].map(tag=>{let p=tag==='hybrid152k'?d.hybrid?.next_call_control:d.scores?.short64?.[tag]?.[0]?.opening_corrected,q=tag==='hybrid152k'?d.hybrid_p2:d.prefix?.[tag]?.[1]?.optimized_early_then_call;
let gap=p&&q!==undefined?f(1-p.mean-q)+'% ['+f(1-p.ci95[1]-q)+', '+f(1-p.ci95[0]-q)+']':'Pending';return '<tr><td>'+tag+'</td><td>'+s(p)+'</td><td>'+(q!==undefined?f(q)+'%':'Pending')+'</td><td>'+gap+'</td></tr>';}).join('');
for(const [tag,rows] of Object.entries(d.curves||{})){let vals=[],x=[],y=[],err=[];for(const row of rows){vals.push(row);if(vals.length<2)continue;let m=vals.reduce((a,b)=>a+b,0)/vals.length,se=Math.sqrt(vals.reduce((a,b)=>a+(b-m)**2,0)/(vals.length-1)/vals.length);x.push(vals.length);y.push(100*m);err.push(196*se)}traces.push({name:tag,x,y,mode:'lines+markers',error_y:{type:'data',array:err}})}
$('refined').textContent='A011 P1 against target-specific refinement (four carried-belief samples, canonical query budgets): '+s(d.scores?.refined4?.A011?.[0]?.opening_corrected);
Plotly.react('studyplot',traces,{title:'P1 vs frozen short-model attacker · precision accumulation',paper_bgcolor:'#192433',plot_bgcolor:'#192433',font:{color:'#e3edf8'},xaxis:{title:'Completed independent public trajectories (n)',dtick:4,gridcolor:'#34475d',minor:{showgrid:true}},yaxis:{title:'Defender P1 win rate (%)',ticksuffix:'%',gridcolor:'#34475d',minor:{showgrid:true}},uirevision:'affordable-v1',dragmode:'zoom',margin:{l:75,r:20,b:65,t:65}},{responsive:true,scrollZoom:true,displaylogo:false});$('studyinfo').textContent=JSON.stringify(d.stage,null,2);}
'''
PAGE=OLD_PAGE.replace('<body>','<body>'+CARD).replace('async function refresh()',JS+'\nasync function refresh()').replace("last=d;let s=d.status||{};","last=d;study(d.study);let s=d.status||{};").replace('Own-D1 · HALF0, GSG and A011','Preserved original own-D1 results (paused)').replace('<h2>What the GPU is doing</h2>','<h2>Original paused evaluation protocol</h2>')


PAGE=PAGE.replace('P1 vs frozen short-model attacker','P1 versus frozen attackers')


def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return None


def jobs():
    out=[]
    names=('run_pbs_surrogate_confirmation.py','run_pbs_short_hybrid_calibration.py','run_pbs_refinement_screen.py','run_pbs_surrogate_audit.py','run_pbs_refinement_budget.py','run_pbs_known_opening_attack.py','run_pbs_particle_refinement.py','run_pbs_handoff_failure_audit.py','run_pbs_query_batch_screen.py')
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            parts=p.read_bytes().decode().split('\x00');script=next((s for s in parts if any(s.endswith(n) for n in names)),None)
            if script is None:continue
            wait=int(parts[parts.index('--wait-pid')+1]) if '--wait-pid' in parts else None
            state='queued' if wait and Path(f'/proc/{wait}').exists() else 'running'
            out.append(Path(script).stem+' · '+state)
        except (OSError,ValueError):pass
    return out


def main(a):
    root=Path('artifacts/pbs_own_d1_20261119');study=Path('artifacts/pbs_surrogate_20261120');js=get_plotlyjs().encode()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.split('?')[0]=='/api/state':
                curves={}
                for tag in ('HALF0','GSG','A011'):
                    paths=sorted((study/'confirm'/'short64'/tag/'records').glob('p1_*.json'),key=lambda p:p.stat().st_mtime)
                    curves[tag]=[r['opening_corrected'] for p in paths if (r:=read(p)) and 'opening_corrected' in r]
                paths=sorted((study/'confirm'/'refined4'/'A011'/'records').glob('p1_*.json'),key=lambda p:p.stat().st_mtime)
                curves['A011 target-specific refinement']=[r['opening_corrected'] for p in paths if (r:=read(p)) and 'opening_corrected' in r]
                hr=read(Path('artifacts/pbs_opening_audit_20261117/hybrid152k_results.json')) or {}
                h2=next((r['defender_win_percent']/100 for r in hr.get('rows',[]) if r.get('defender')==1 and r.get('attacker_decisions')==2),None)
                info=dict(scores=read(study/'confirmation_results.json'),prefix=read(study/'exact_prefix_controls.json'),
                    hybrid=read(study/'matched_hybrid_short64.json'),hybrid_p2=h2,curves=curves,jobs=jobs(),stage=read(root/'optimization_status.json'))
                body=json.dumps(dict(status=read(root/'optimization_status.json'),results=read(root/'results.json'),
                    alive=True,study=info,now=time.time())).encode();kind='application/json'
            elif self.path.split('?')[0]=='/plotly.js':body=js;kind='application/javascript'
            else:body=PAGE.encode();kind='text/html; charset=utf-8'
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','max-age=86400' if kind=='application/javascript' else 'no-store');self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('0.0.0.0',a.port),Handler).serve_forever()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=18810);main(p.parse_args())
