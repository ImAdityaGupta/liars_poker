"""Read-only dashboard for the cold, batched learning run."""
import argparse,json,os,sys,subprocess
from pathlib import Path
from http.server import ThreadingHTTPServer
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
from scripts import monitor_pbs_sog as base
base.OUT=Path('artifacts/pbs_sog_cold_20261121')
original=base.payload
def payload():
    v=original();events=base.lines('events.jsonl')
    v['batches']=[r for r in events if r.get('stage')=='labels'];return v
base.payload=payload
base.PAGE=base.PAGE.replace('5v5 · deterministic growing resolver','5v5 · cold start, broader search supervision')
base.PAGE=base.PAGE.replace("using A011's value network; it is not the original A011 policy",'using an untrained correction network (CALL baseline); no A011 weights or replay')
base.PAGE=base.PAGE.replace('<div id="wins" class="chart"></div>', '<div id="wins" class="chart"></div><div id="gap" class="chart"></div>')
base.PAGE=base.PAGE.replace('<h2>Value learning</h2>','<h2>Value learning</h2><p>Entire public histories are held out together. This is stricter than splitting individual captured ranges. The validation population changes as data accumulate.</p>')
start=base.PAGE.index('<section><h2>Measured GPU throughput')
end=base.PAGE.index('<details>',start)
base.PAGE=base.PAGE[:start]+'''<section><h2>Actual teacher batches</h2><p>Distinct PBSs solved together, not the configured batch cap. Each point is a completed batch. Early targets use 512 CFR updates; later targets use 256. Hover for the budget and latest claim.</p><div id="speed" class="chart"></div><div id="batches" class="chart"></div></section>'''+base.PAGE[end:]
start=base.PAGE.index('let b={};')
end=base.PAGE.index('}catch(e)',start)
base.PAGE=base.PAGE[:start]+'''
let dg=d.evals.filter(r=>r.opponent==='D1');
Plotly.react('gap',[{name:'Own-D1 gap',x:dg.map(r=>r.round),y:dg.map(r=>100-r.scores.P1.win_percent-r.scores.P2.win_percent),mode:'lines+markers',error_y:{type:'data',array:dg.map(r=>Math.hypot(...['P1','P2'].map(k=>r.scores[k].ci95?(r.scores[k].ci95[1]-r.scores[k].ci95[0])/2:0))),visible:true}}],layout('Completed learning round','Own-D1 gap (percentage points)'),config);
let bb={};for(let r of d.batches){let key=(r.teacher_updates||'?')+' teacher updates';(bb[key]??=[]).push(r)}
Plotly.react('speed',Object.entries(bb).map(([name,v])=>({name,x:v.map(r=>r.round+r.completed/r.requested),y:v.map(r=>r.batch/r.batch_seconds),mode:'markers',customdata:v.map(r=>[r.batch,r.last,r.batch_seconds]),hovertemplate:'Round progress %{x:.2f}<br>%{y:.2f} PBS/s<br>Batch %{customdata[0]}; last claim %{customdata[1]}<br>%{customdata[2]:.2f} seconds<extra>%{fullData.name}</extra>'})),layout('Learning round + fraction of label budget','Solved PBSs / second'),config);
Plotly.react('batches',Object.entries(bb).map(([name,v])=>({name,x:v.map(r=>r.round+r.completed/r.requested),y:v.map(r=>r.batch),mode:'markers'})),layout('Learning round + fraction of label budget','Distinct PBSs per teacher batch'),config);
'''+base.PAGE[end:]
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=18812);p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        base.OUT.mkdir(parents=True,exist_ok=True)
        with (base.OUT/'dashboard.log').open('a') as f:q=subprocess.Popen([sys.executable,__file__,'--port',str(a.port)],stdout=f,stderr=f,start_new_session=True,stdin=subprocess.DEVNULL)
        print(json.dumps(dict(pid=q.pid,port=a.port)))
    else:ThreadingHTTPServer(('0.0.0.0',a.port),base.Handler).serve_forever()
