"""Read-only, live monitor for a neural CFR+ training and publication run."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import time


HTML = r'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Showdown · six-rank 2v2</title><style>
:root{color-scheme:dark;--bg:#0c1421;--panel:#142135;--line:#29394e;--text:#e8effb;--muted:#a9bad0;--green:#60ddba;--blue:#69adff;--gold:#e7bc69;--red:#ff9a9a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,sans-serif}
main{max-width:1450px;margin:auto;padding:30px}h1{font-size:34px;margin:6px 0}h2{font-size:20px;margin:0 0 12px}p{color:var(--muted);margin:8px 0 16px}.eyebrow{color:var(--green);letter-spacing:3px;font-size:12px;font-weight:700}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px;margin:24px 0}.card,section{background:var(--panel);border:1px solid #26364d;border-radius:14px;padding:20px}.card .big{font-size:27px;font-weight:650;line-height:1.2;margin:8px 0}.muted,small{color:var(--muted)}.bar{height:8px;background:#26364d;border-radius:5px;overflow:hidden;margin:14px 0 8px}.fill{height:100%;width:0;background:var(--green);transition:width .3s}
.axis-controls{display:flex;align-items:center;gap:18px;flex-wrap:wrap;margin:14px 0 20px;color:var(--muted)}.axis-controls label{display:flex;align-items:center;gap:8px;cursor:pointer}.axis-controls select{padding:8px;background:#22344d;border:1px solid #3c506b;color:var(--text);border-radius:8px;font:inherit}.axis-controls input{accent-color:var(--green);width:18px;height:18px}
section{margin:18px 0}.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(450px,1fr));gap:18px}.two section{margin:0}canvas{display:block;width:100%;height:310px}.legend{display:flex;gap:22px;flex-wrap:wrap;margin:4px 0 12px}.legend span::before{content:'â— ';color:var(--swatch)}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:11px 10px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}th{color:#cfdbeb}td small{display:block}tr:last-child td{border-bottom:0}.error{color:var(--red)}details{margin-top:12px;color:var(--muted)}summary{cursor:pointer}pre{white-space:pre-wrap;max-height:300px;overflow:auto}footer{color:var(--muted);margin:20px 0}
@media(max-width:680px){main{padding:16px}.two{display:block}.two section{margin:18px 0}h1{font-size:28px}}
</style><style>canvas{touch-action:none;cursor:crosshair}.chart-heading{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}.chart-heading h2{margin:0}.chart-controls{display:flex;gap:5px;flex-wrap:wrap}.chart-controls button,.reset-zoom{min-width:38px;padding:7px 9px;background:#22344d;border:1px solid #3c506b;color:var(--text);border-radius:7px;font:600 14px system-ui;cursor:pointer}.chart-controls button:hover,.reset-zoom:hover{background:#304967;border-color:#69adff}.chart-controls button:focus-visible,.reset-zoom:focus-visible{outline:2px solid #69adff;outline-offset:2px}</style></head><body><main>
<div class="eyebrow">SHOWDOWN / SIX RANKS / TWO CARDS EACH</div><h1>Neural CFR+ training</h1>
<p>Both seats train from scratch. Published O4 policies are tested against their own receding depth-one responders. Higher target win rates and a lower discovered gap are better.</p>
<div class="grid">
 <div class="card"><div class="muted">Run state</div><div class="big" id="state">Connecting…</div><div id="stage" class="muted">Waiting for data</div></div>
 <div class="card"><div class="muted">CFR+ updates</div><div class="big" id="updates">—</div><div class="bar"><div class="fill" id="trainingFill"></div></div><small id="trainingSub">Target 4,000</small></div>
 <div class="card"><div class="muted">Current publication</div><div class="big" id="publication">—</div><div class="bar"><div class="fill" id="evalFill"></div></div><small id="publicationSub">First at update 250</small></div>
 <div class="card"><div class="muted">Machine</div><div class="big" id="gpu">—</div><div id="disk" class="muted">Checking GPU and disk</div></div>
</div><p id="error" class="error" role="alert"></p>
<div class="axis-controls"><label for="xAxis">X axis <select id="xAxis"><option value="roots">Cumulative sampled roots, both seats</option><option value="edges">Cumulative sampled claim edges</option><option value="iteration">CFR+ updates</option></select></label><span>Both axes logarithmic. Use the chart buttons, scroll to zoom, or drag to pan.</span></div>
<section><div class="chart-heading"><h2>Discovered gap</h2><div class="chart-controls"><button data-zoom="gapChart" data-action="xin">X +</button><button data-zoom="gapChart" data-action="xout">X −</button><button data-zoom="gapChart" data-action="yin">Y +</button><button data-zoom="gapChart" data-action="yout">Y −</button><button data-zoom="gapChart" data-action="left">←</button><button data-zoom="gapChart" data-action="right">→</button><button class="reset-zoom" data-reset-chart="gapChart">Reset</button></div></div><p>Gap = 1 − P1 target win rate − P2 target win rate. This is a sampled depth-one diagnostic, with 95% Monte Carlo intervals. It does not bound stronger attacks.</p><canvas id="gapChart" aria-label="Discovered gap by CFR update" tabindex="0"></canvas></section>
<div class="two"><section><div class="chart-heading"><h2>Target win rates</h2><div class="chart-controls"><button data-zoom="seatChart" data-action="xin">X +</button><button data-zoom="seatChart" data-action="xout">X −</button><button data-zoom="seatChart" data-action="yin">Y +</button><button data-zoom="seatChart" data-action="yout">Y −</button><button data-zoom="seatChart" data-action="left">←</button><button data-zoom="seatChart" data-action="right">→</button><button class="reset-zoom" data-reset-chart="seatChart">Reset</button></div></div><div class="legend"><span style="--swatch:var(--green)">P1 versus own D1</span><span style="--swatch:var(--blue)">P2 versus own D1</span></div><canvas id="seatChart" aria-label="P1 and P2 win rates by CFR update" tabindex="0"></canvas></section>
<section><div class="chart-heading"><h2>Training pace</h2><div class="chart-controls"><button data-zoom="edgeChart" data-action="xin">X +</button><button data-zoom="edgeChart" data-action="xout">X −</button><button data-zoom="edgeChart" data-action="yin">Y +</button><button data-zoom="edgeChart" data-action="yout">Y −</button><button data-zoom="edgeChart" data-action="left">←</button><button data-zoom="edgeChart" data-action="right">→</button><button class="reset-zoom" data-reset-chart="edgeChart">Reset</button></div></div><p>Actual sampled claim edges per update, by seat. The root controller adjusts work toward the current combined edge target.</p><div class="legend"><span style="--swatch:var(--green)">P1 edges</span><span style="--swatch:var(--blue)">P2 edges</span></div><canvas id="edgeChart" aria-label="Sampled claim edges by CFR update" tabindex="0"></canvas></section></div>
<section><h2>Published policies</h2><div class="scroll"><table><thead><tr><th>Update</th><th>Cumulative roots, both seats</th><th>Cumulative edges</th><th>P1 wins vs D1 · 95% CI</th><th>P2 wins vs D1 · 95% CI</th><th>Discovered gap · 95% CI</th><th>Games per seat</th></tr></thead><tbody id="results"></tbody></table></div></section>
<div class="two"><section><h2>Latest update</h2><div id="latestTraining" class="scroll">Waiting for training</div></section>
<section><h2>Publication cycle</h2><p>Train to a scheduled update, fit the O4 average policy, score 1,048,576 games per seat, then resume training. The next publication starts after the current evaluation finishes.</p><div id="cycle" class="muted">Waiting for publication</div></section></div>
<section><details><summary>Raw status, evaluation queue and training details</summary><pre id="details"></pre></details></section>
<footer id="updated">Connecting…</footer></main><script>
const $=id=>document.getElementById(id),colors={p1:'#60ddba',p2:'#69adff',gap:'#e7bc69'};let latest;const chartViews=new Map(),chartRanges=new Map();
const num=(x,d=0)=>Number.isFinite(x)?Number(x).toLocaleString(undefined,{maximumFractionDigits:d}):'—';
const percent=(x,d=3)=>Number.isFinite(x)?(100*x).toFixed(d)+'%':'—';
const secs=x=>Number.isFinite(x)?(x<60?x.toFixed(1)+' s':(x/60).toFixed(1)+' min'):'—';
const ci=(x,interval)=>percent(x)+(interval?' <small>['+interval.map(v=>percent(v)).join(', ')+']</small>':'');
const table=(head,rows)=>'<table><thead><tr>'+head.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
const xValue=r=>$('xAxis').value==='edges'?r.cumulative_sampled_claim_edges:$('xAxis').value==='iteration'?r.iteration:r.cumulative_roots;
const xLabel=x=>$('xAxis').value==='edges'?(x>=1e6?(x/1e6).toFixed(1)+'M':x>=1e3?(x/1e3).toFixed(1)+'k':num(x)):x>=1e9?(x/1e9).toFixed(1)+'B':x>=1e6?(x/1e6).toFixed(1)+'M':x>=1e3?(x/1e3).toFixed(1)+'k':num(x);

function axisTicks(lo,hi,pixels){
 const ticks=[];if(!(lo>0&&hi>lo))return ticks;
 if(hi/lo>=10){
  for(let e=Math.floor(Math.log10(lo));e<=Math.ceil(Math.log10(hi));e++)for(let m=1;m<=9;m++){
   const value=m*10**e;if(value>=lo&&value<=hi)ticks.push({value,major:[1,2,5].includes(m),step:10**e});
  }
 }else{
  const wanted=(hi-lo)/Math.max(4,Math.floor(pixels/85)),unit=10**Math.floor(Math.log10(wanted));
  const step=[1,2,2.5,5,10].map(v=>v*unit).find(v=>v>=wanted),minor=step/5;
  for(let i=Math.ceil(lo/minor);i<=Math.floor(hi/minor)&&ticks.length<200;i++)ticks.push({value:i*minor,major:i%5===0,step});
 }
 return ticks;
}
function tickLabel(value,step,percent=false){
 const scale=percent?100:value>=1e9?1e-9:value>=1e6?1e-6:value>=1e3?1e-3:1;
 const suffix=percent?'%':value>=1e9?'B':value>=1e6?'M':value>=1e3?'k':'';
 const digits=Math.max(0,Math.min(10,-Math.floor(Math.log10(step*scale))+1));
 return Number((value*scale).toFixed(digits)).toLocaleString(undefined,{maximumFractionDigits:digits})+suffix;
}

function niceLogBounds(values){const lo=Math.min(...values),hi=Math.max(...values);return lo===hi?[lo/1.25,hi*1.25]:[lo/1.1,hi*1.1]}
function chart(id,series,{kind='percent'}={}){
 const canvas=$(id),width=Math.max(320,canvas.clientWidth),height=310,dpr=window.devicePixelRatio||1;
 if(canvas.width!==Math.round(width*dpr)||canvas.height!==Math.round(height*dpr)){canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr)}const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,width,height);
 const valid=p=>Number.isFinite(p.x)&&p.x>0&&Number.isFinite(p.y)&&p.y>0;
 const points=series.flatMap(s=>s.points).filter(valid);
 if(!points.length){ctx.fillStyle='#a9bad0';ctx.font='14px system-ui';ctx.fillText(id==='edgeChart'?'Training measurements will appear shortly':'Waiting for the first completed evaluation',50,150);return}
 const xs=points.map(p=>p.x),ys=points.flatMap(p=>p.ci&&p.ci.every(v=>Number.isFinite(v)&&v>0)?p.ci:[p.y]);let [xmin,xmax]=niceLogBounds(xs),[ymin,ymax]=niceLogBounds(ys);if(xmin===xmax){xmin/=2;xmax*=2}if(ymin===ymax){ymin/=2;ymax*=2}
 const defaults=[xmin,xmax,ymin,ymax];chartRanges.set(id,defaults);const view=chartViews.get(id);if(view)[xmin,xmax,ymin,ymax]=view;
 const lx0=Math.log10(xmin),lx1=Math.log10(xmax),ly0=Math.log10(ymin),ly1=Math.log10(ymax);
 const X=x=>82+(Math.log10(x)-lx0)/(lx1-lx0)*(width-118),Y=y=>height-58-(Math.log10(y)-ly0)/(ly1-ly0)*(height-94);
 const tickInfo={};
 function grid(lo,hi,axis){const ticks=axisTicks(lo,hi,axis==='x'?width-118:height-94);tickInfo[axis]=ticks.filter(t=>t.major).map(t=>tickLabel(t.value,t.step,axis==='y'&&kind==='percent'));for(const {value:v,major,step} of ticks){ctx.strokeStyle=major?'#40516a':'#26364d';ctx.lineWidth=major?1:.65;ctx.beginPath();if(axis==='y'){ctx.moveTo(76,Y(v));ctx.lineTo(width-22,Y(v))}else{ctx.moveTo(X(v),12);ctx.lineTo(X(v),height-52)}ctx.stroke();if(major){ctx.fillStyle='#c0cde0';ctx.font='11px system-ui';if(axis==='y')ctx.fillText(tickLabel(v,step,kind==='percent'),28,Y(v)+4);else{ctx.textAlign='center';ctx.fillText(tickLabel(v,step),X(v),height-34);ctx.textAlign='left'}}}}
 grid(ymin,ymax,'y');grid(xmin,xmax,'x');canvas.dataset.ticks=JSON.stringify(tickInfo);ctx.fillStyle='#c0cde0';ctx.font='12px system-ui';ctx.textAlign='center';ctx.fillText($('xAxis').selectedOptions[0].text,width/2,height-7);ctx.save();ctx.translate(13,height/2);ctx.rotate(-Math.PI/2);ctx.fillText(kind==='percent'?'Win rate / discovered gap (%)':'Sampled claim edges per update',0,0);ctx.restore();ctx.textAlign='left';
 ctx.save();ctx.beginPath();ctx.rect(82,36,width-118,height-94);ctx.clip();
 for(const s of series){const ps=s.points.filter(valid).sort((a,b)=>a.x-b.x);ctx.strokeStyle=s.color;ctx.fillStyle=s.color;ctx.lineWidth=2;ctx.beginPath();ps.forEach((p,i)=>i?ctx.lineTo(X(p.x),Y(p.y)):ctx.moveTo(X(p.x),Y(p.y)));ctx.stroke();for(const p of ps){if(p.ci&&p.ci.every(v=>Number.isFinite(v)&&v>0)){ctx.beginPath();ctx.moveTo(X(p.x),Y(p.ci[0]));ctx.lineTo(X(p.x),Y(p.ci[1]));ctx.stroke();ctx.beginPath();ctx.moveTo(X(p.x)-5,Y(p.ci[0]));ctx.lineTo(X(p.x)+5,Y(p.ci[0]));ctx.moveTo(X(p.x)-5,Y(p.ci[1]));ctx.lineTo(X(p.x)+5,Y(p.ci[1]));ctx.stroke()}ctx.beginPath();ctx.arc(X(p.x),Y(p.y),4,0,Math.PI*2);ctx.fill()}}
 ctx.restore();
}
function adjustChart(id,action){const v=chartViews.get(id)||chartRanges.get(id);if(!v)return;let [x0,x1,y0,y1]=v;const zoom=(a,b,f)=>{const mid=(Math.log(a)+Math.log(b))/2,half=(Math.log(b)-Math.log(a))*f/2;return [Math.exp(mid-half),Math.exp(mid+half)]},pan=(a,b,d)=>{const shift=(Math.log(b)-Math.log(a))*d;return [Math.exp(Math.log(a)+shift),Math.exp(Math.log(b)+shift)]};if(action==='xin'||action==='xout')[x0,x1]=zoom(x0,x1,action==='xin'?.72:1.39);if(action==='yin'||action==='yout')[y0,y1]=zoom(y0,y1,action==='yin'?.72:1.39);if(action==='left'||action==='right')[x0,x1]=pan(x0,x1,action==='left'?.2:-.2);chartViews.set(id,[x0,x1,y0,y1]);latest&&render(latest)}
function render(d){latest=d;const s=d.status||{},q=d.queue||{},t=d.training||{},loop=s.publication_loop||{},iteration=s.iteration??t.iteration??0;
 const stage=loop.stage==='evaluating'?'Evaluating O4':s.status==='fitting_o4'?'Fitting O4':loop.stage==='training_and_o4'?'Training CFR+':loop.stage==='complete'?'Finished':loop.stage==='error'?'Error':s.status||'Preparing';
 $('state').textContent=stage;$('stage').textContent=loop.boundary?'Publication at update '+num(loop.boundary):'Loading publication cycle';
 $('updates').textContent=num(iteration)+(loop.continuous?'': ' / '+num(d.target_iteration||2000));$('trainingFill').style.width=Math.min(100,100*iteration/(loop.continuous?loop.boundary:(d.target_iteration||2000)))+'%';$('trainingSub').textContent='Measured training '+secs(s.measured_training_s)+(loop.boundary?' · next publication '+num(loop.boundary):'');
 const target=q.target_games??loop.games_per_seat??1048576,done=q.games_per_seat??0;
 $('publication').textContent=loop.stage==='evaluating'?num(done)+' / '+num(target):loop.boundary?'Update '+num(loop.boundary):'Pending';
 $('evalFill').style.width=loop.stage==='evaluating'?Math.min(100,100*done/target)+'%':(loop.stage==='complete'?'100%':'0%');
 $('publicationSub').textContent=loop.stage==='evaluating'?'Games per seat · '+(q.status||'running'):s.status==='fitting_o4'?'Training the published average policy':loop.stage==='complete'?'All planned publications complete':'Evaluation begins after O4 fit';
 $('gpu').textContent=d.gpu?.utilization_percent!=null?num(d.gpu.utilization_percent)+'% GPU':'GPU —';
 $('disk').textContent=(d.gpu?.memory_used_mib!=null?num(d.gpu.memory_used_mib)+' MiB VRAM · ':'')+(Number.isFinite(d.free_gib)?d.free_gib.toFixed(1)+' GiB free disk':'Disk unavailable');
 $('error').textContent=loop.error||q.error||'';
 const rows=d.evaluations||[];
 chart('gapChart',[{color:colors.gap,points:rows.map(r=>({x:xValue(r),y:r.exploitability_estimate,ci:r.low!=null&&r.high!=null?[r.low,r.high]:null}))}]);
 chart('seatChart',[{color:colors.p1,points:rows.map(r=>({x:xValue(r),y:r.target_p1_win,ci:r.target_p1_ci95}))},{color:colors.p2,points:rows.map(r=>({x:xValue(r),y:r.target_p2_win,ci:r.target_p2_ci95}))}]);
 const training=d.training_curve||[];chart('edgeChart',[{color:colors.p1,points:training.map(r=>({x:xValue(r),y:r.edges?.[0]}))},{color:colors.p2,points:training.map(r=>({x:xValue(r),y:r.edges?.[1]}))}],{kind:'edges'});
 $('results').replaceChildren(...rows.map(r=>{const tr=document.createElement('tr');for(const cell of [num(r.iteration),num(r.cumulative_roots),num(r.cumulative_sampled_claim_edges),ci(r.target_p1_win,r.target_p1_ci95),ci(r.target_p2_win,r.target_p2_ci95),ci(r.exploitability_estimate,r.low!=null&&r.high!=null?[r.low,r.high]:null),num(r.games_per_seat)]){const td=document.createElement('td');td.innerHTML=cell;tr.append(td)}return tr}));
 $('latestTraining').innerHTML=table(['Seat','Roots','Sampled edges','Traversal','Regret fit','Average fit'],[0,1].map((i)=>['P'+(i+1),num(t.roots_by_player?.[i]),num(t.sampled_claim_edges_by_player?.[i]),secs(t.traversal_s_by_player?.[i]),secs(t.regret_training_s_by_player?.[i]),secs(t.strategy_training_s_by_player?.[i])]));
 $('cycle').textContent='Stage: '+stage+' · current target '+num(loop.boundary||250)+' · '+(q.status==='evaluating'?'scoring '+num(done)+' / '+num(target)+' games per seat':'training and publication proceed in sequence');
 $('details').textContent=JSON.stringify({status:s,queue:q,training:t,latest_evaluation:rows.at(-1)},null,2);
 $('updated').textContent='Last refreshed '+new Date().toLocaleTimeString()+' · auto refresh every 10 seconds';}
async function refresh(){try{const response=await fetch('/data',{cache:'no-store',signal:AbortSignal.timeout(10000)});if(!response.ok)throw Error(response.status);render(await response.json());$('error').textContent=$('error').textContent||''}catch(e){$('error').textContent='Dashboard connection: '+e}finally{setTimeout(refresh,10000)}}
function attachZoom(){for(const canvas of document.querySelectorAll('canvas')){let drag=null;canvas.addEventListener('wheel',event=>{event.preventDefault();const id=canvas.id,view=chartViews.get(id)||chartRanges.get(id);if(!view)return;const rect=canvas.getBoundingClientRect(),fx=Math.max(0,Math.min(1,(event.clientX-rect.left)/rect.width)),fy=1-Math.max(0,Math.min(1,(event.clientY-rect.top)/rect.height)),factor=Math.exp(Math.max(-1,Math.min(1,event.deltaY/450))),zoom=(a,b,f,t)=>{const la=Math.log(a),lb=Math.log(b),c=la+(lb-la)*t,span=(lb-la)*f;return [Math.exp(c-t*span),Math.exp(c+(1-t)*span)]},[x0,x1]=zoom(view[0],view[1],factor,fx),[y0,y1]=zoom(view[2],view[3],factor,fy);chartViews.set(id,[x0,x1,y0,y1]);latest&&render(latest)}, {passive:false});canvas.addEventListener('pointerdown',event=>{if(event.button!==0)return;drag={x:event.clientX,y:event.clientY,view:chartViews.get(canvas.id)||chartRanges.get(canvas.id)};canvas.setPointerCapture(event.pointerId)});canvas.addEventListener('pointermove',event=>{if(!drag)return;const rect=canvas.getBoundingClientRect(),dx=(event.clientX-drag.x)/rect.width,dy=(event.clientY-drag.y)/rect.height,v=drag.view,shift=(a,b,d)=>{const s=(Math.log(b)-Math.log(a))*d;return [Math.exp(Math.log(a)-s),Math.exp(Math.log(b)-s)]},[x0,x1]=shift(v[0],v[1],dx),[y0,y1]=shift(v[2],v[3],-dy);chartViews.set(canvas.id,[x0,x1,y0,y1]);latest&&render(latest)});canvas.addEventListener('pointerup',()=>drag=null);canvas.addEventListener('pointercancel',()=>drag=null);canvas.addEventListener('dblclick',()=>{chartViews.delete(canvas.id);latest&&render(latest)})}for(const button of document.querySelectorAll('[data-reset-chart]'))button.addEventListener('click',()=>{chartViews.delete(button.dataset.resetChart);latest&&render(latest)})}
attachZoom();document.querySelectorAll('[data-zoom]').forEach(button=>button.addEventListener('click',()=>adjustChart(button.dataset.zoom,button.dataset.action)));refresh();window.addEventListener('resize',()=>latest&&render(latest));$('xAxis').addEventListener('change',()=>{chartViews.clear();latest&&render(latest)});
</script></body></html>'''


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def gpu_status() -> dict:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"], text=True, timeout=3,
        )
        utilization, memory = (int(x.strip()) for x in output.splitlines()[0].split(","))
        return {"utilization_percent": utilization, "memory_used_mib": memory}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {}


def training_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    # Around 2,000 compact lines in this run; read-only and independent of the
    # trainer. Ignore a partially written final JSONL line during refresh.
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
            if isinstance(row.get("iteration"), int):
                rows.append(row)
        except ValueError:
            continue
    return rows


def target_scores(results: list[dict]) -> list[dict]:
    for row in results:
        row["target_p1_win"] = 1 - row["p_second"]
        row["target_p2_win"] = 1 - row["p_first"]
        ci = row.get("seat_ci95")
        row["target_p1_ci95"] = [1 - ci[1][1], 1 - ci[1][0]] if ci else None
        row["target_p2_ci95"] = [1 - ci[0][1], 1 - ci[0][0]] if ci else None
    return results


def evaluation_rows(run: Path) -> list[dict]:
    return target_scores(sorted((read_json(p) for p in (run/'sampled_evaluation').glob('*/summary.json')),
                                key=lambda row:row.get('iteration',-1)))


def payload(run: Path, evaluation: Path | None = None, history_run: Path | None = None,
            target_iteration: int = 2000, include_machine: bool = True) -> dict:
    evaluation = evaluation or run / "sampled_evaluation"
    measurements = training_rows(run / "training.jsonl")
    training = measurements[-1] if measurements else {}
    keys = ("iteration", "roots_by_player", "sampled_claim_edges_by_player",
            "traversal_s_by_player", "regret_training_s_by_player", "strategy_training_s_by_player",
            "regret_loss", "strategy_loss")
    def with_roots(rows):
        cumulative = 0
        output = []
        for row in rows:
            per_player = row.get('cumulative_roots_per_player')
            explicit = row.get('cumulative_roots')
            if per_player is not None:
                total_roots = 2 * per_player
                cumulative = total_roots
            elif explicit is not None:
                total_roots = sum(explicit) if isinstance(explicit, (list, tuple)) else explicit
                cumulative = total_roots
            else:
                roots = row.get('roots_by_player') or []
                cumulative += sum(roots)
                total_roots = cumulative or None
            output.append({"iteration": row["iteration"],
                           "cumulative_sampled_claim_edges": row.get("cumulative_sampled_claim_edges"),
                           "cumulative_roots": total_roots,
                           "edges": row.get("sampled_claim_edges_by_player")})
        return output
    all_curve = with_roots(measurements)
    curve = [row for row, source in zip(all_curve, measurements)
             if source["iteration"] % 5 == 0 or source is training]
    results = sorted((read_json(path) for path in evaluation.glob("*/summary.json")),
                     key=lambda row: row.get("iteration", -1))
    visited = {run.resolve()}
    while history_run is not None and history_run.resolve() not in visited:
        visited.add(history_run.resolve())
        past = training_rows(history_run / "training.jsonl")
        past_curve = with_roots(past)
        curve = ([row for row, source in zip(past_curve, past)
                  if source["iteration"] % 5 == 0] + curve)
        results = sorted([read_json(path) for path in
                          (history_run / "sampled_evaluation").glob("*/summary.json")] + results,
                         key=lambda row: row.get("iteration", -1))
        parent = read_json(history_run / "manifest.json").get("forked_from")
        history_run = Path(parent) if parent else None
    target_scores(results)
    root_by_iteration={row['iteration']:row.get('cumulative_roots') for row in curve
                       if row.get('cumulative_roots') is not None}
    for row in results:row['cumulative_roots']=root_by_iteration.get(row.get('iteration'))
    try:
        free_gib = shutil.disk_usage(run).free / 2**30
    except OSError:
        free_gib = None
    return {"status": {**read_json(run / "summary.json"),
                       "publication_loop": read_json(run / "publication_loop.json")},
            "queue": read_json(evaluation / "queue.json"),
            "training": {key: training.get(key) for key in keys},
            "training_curve": curve, "evaluations": results,
            "gpu": gpu_status() if include_machine else {}, "free_gib": free_gib, "updated_unix": time.time(),
            "target_iteration": target_iteration}


def serve(run: Path, port: int = 18804, evaluation: Path | None = None,
          history_run: Path | None = None, target_iteration: int = 2000) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ("/", "/data"):
                self.send_error(404)
                return
            content = HTML.encode() if self.path == "/" else json.dumps(
                payload(run, evaluation, history_run, target_iteration)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8" if self.path == "/" else "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format, *args):
            pass

    print(f"Read-only monitor: http://127.0.0.1:{port}", flush=True)
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--evaluation-dir", type=Path)
    parser.add_argument("--history-run-dir", type=Path)
    parser.add_argument("--target-iteration", type=int, default=2000)
    parser.add_argument("--port", type=int, default=18804)
    options = parser.parse_args()
    serve(options.run_dir, options.port, options.evaluation_dir,
          options.history_run_dir, options.target_iteration)
