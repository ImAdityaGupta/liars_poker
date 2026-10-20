import argparse
from collections import defaultdict
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from statistics import mean
import threading
import time
from urllib.parse import parse_qs, urlsplit


COLORS = dict(zip(("A2", "A4", "A8", "B4", "B84", "B8", "C12", "C20", "C30"),
                  ("#444444", "#0072b2", "#56b4e9", "#009e73", "#7b8d00", "#b18a00", "#d55e00", "#9b59b6", "#cc79a7")))
COLORS.update(dict(zip(("N8Ref", "N12", "N16", "N24", "NP25", "NP50", "NFit48", "NFit96", "NLR6", "NLR10"),
                      ("#444444", "#0072b2", "#009e73", "#d55e00", "#9b59b6", "#cc79a7", "#b18a00", "#7b8d00", "#327c9c", "#8c564b"))))
COLORS.update({"W1-8": "#0072b2", "Wsqrt-8": "#d55e00", "W1-42": "#009e73"})
OVERNIGHT_ARMS = ("A9_E1M_F48", "A8_Q2", "A7_12_12", "A6_8_4", "A5_L6_F48", "A4_F96", "A3_F48", "A2_L10", "A1_L6")
OVERNIGHT_ARMS += ("A2_L3_FORK",)
COLORS.update(dict(zip(OVERNIGHT_ARMS,
                       ("#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d", "#1f78b4", "#b15928"))))
COLORS["A2_L3_FORK"] = "#33a02c"
PLATEAU_ARMS = ("C", "F", "D", "M", "L", "LF", "DL", "D24", "D10", "D2M", "D4M", "D8M", "D8M_W16", "D8M_F480", "D8M_L6", "S8X2", "S8X2_K24", "S8X2_K24_EARLY", "S8X2_K24_CALL2", "S8X2_K24_B16", "S8X2_K24_L1", "S8X2_K24_B16_L1")
COLORS.update(dict(zip(PLATEAU_ARMS,
                       ("#0072b2", "#e69f00", "#009e73", "#cc79a7", "#d55e00", "#7b61a8", "#333333", "#56b4e9", "#b85c38", "#8c56a1"))))
COLORS["D4M"] = "#142d5c"
COLORS["D8M"] = "#c77605"
COLORS["D8M_W16"] = "#174a8b"
COLORS["D8M_F480"] = "#9b59b6"
COLORS["D8M_L6"] = "#009e73"
COLORS["S8X2"] = "#d1495b"
COLORS["S8X2_K24"] = "#6c3ab2"
COLORS["S8X2_K24_EARLY"] = "#008577"
COLORS["S8X2_K24_CALL2"] = "#e69f00"
COLORS["S8X2_K24_B16"] = "#0072b2"
COLORS["S8X2_K24_L1"] = "#d55e00"
COLORS["S8X2_K24_B16_L1"] = "#009e73"


def training_screen(arm):
    if arm in PLATEAU_ARMS:
        return "plateau"
    if arm in OVERNIGHT_ARMS:
        return "overnight"
    return "stage_a" if arm.startswith("W") else "new" if arm.startswith("N") else "original"


def add_total_cumulative_edges(rows, origins):
    totals = {}
    for row in sorted(rows, key=lambda item: (item["arm"], item["iteration"])):
        observed = row.get("total_cumulative_edges")
        if isinstance(observed, (int, float)) and math.isfinite(observed) and observed > 0:
            totals[row["arm"]] = observed
            continue
        row["total_cumulative_edges"] = None
        origin = origins.get(row["arm"])
        if origin is None or row["iteration"] <= origin["iteration"]:
            continue
        totals[row["arm"]] = totals.get(row["arm"], origin["total_edges"]) + row["edges"]
        row["total_cumulative_edges"] = totals[row["arm"]]
source = (Path(__file__).parent / "monitor_cfr_plus_69_lr_screen.py").read_text(encoding="utf-8")
GRAPH = "function axisTicks" + source.split("function axisTicks", 1)[1].split("function summary", 1)[0]
GRAPH = GRAPH.replace(
    "const c=$(id),dpr=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;",
    "const target=$(id),dpr=devicePixelRatio||1,w=target.clientWidth,h=target.clientHeight;"
    "if(w<100||h<100)return;const c=document.createElement('canvas');",
).replace(
    "const ctx=c.getContext('2d');ctx.scale(dpr,dpr);ctx.clearRect(0,0,w,h);",
    "const ctx=c.getContext('2d');ctx.scale(dpr,dpr);ctx.clearRect(0,0,w,h);"
    "function paint(){if(target.width!==c.width)target.width=c.width;"
    "if(target.height!==c.height)target.height=c.height;const output=target.getContext('2d');"
    "output.save();output.setTransform(1,0,0,1,0,0);output.globalCompositeOperation='copy';"
    "output.drawImage(c,0,0);output.restore();}",
).replace("top+35);return;}", "top+35);paint();return;}")
GRAPH = GRAPH.replace(
    "const ymin=logarithmic?Math.max(.0001,minimum(positives)*.7):Math.max(0,minimum(scores)-.015);",
    "const linearPad=Math.max(.015,Math.abs(maximum(scores))*.05,(maximum(scores)-minimum(scores))*.05);"
    "const ymin=logarithmic?Math.max(.0001,data.yDomain?.[0]??minimum(positives)*.7):(data.yDomain?.[0]??Math.max(0,minimum(scores)-linearPad));",
).replace(
    "const ymax=logarithmic?maximum(positives)*1.2:Math.min(1,maximum(scores)+.015);",
    "const ymax=logarithmic?(data.yDomain?.[1]??maximum(positives)*1.2):(data.yDomain?.[1]??(maximum(scores)+linearPad));",
).replace(
    "const references=logarithmic?(data.depth1_call?.results||[]).filter(item=>['J','S'].includes(item.arm)&&item.exploitability_estimate>0):[];",
    "const references=logarithmic&&!data.hideReferences?(data.depth1_call?.results||[]).filter(item=>['J','S'].includes(item.arm)&&item.exploitability_estimate>0):[];",
)
GRAPH = GRAPH.replace(
    "if(logarithmic){\n  const ticks=[];\n  const multipliers=Math.log10(maximum/minimum)<1?[1,1.5,2,3,4,5,6,8]:[1,2,5];",
    "if(logarithmic){\n  const logSpan=Math.log10(maximum/minimum);\n  if(logSpan<.25){const rough=(maximum-minimum)/target,power=10**Math.floor(Math.log10(rough));"
    "const step=([1,2,2.5,5,10].find(value=>value*power>=rough)||10)*power;const localTicks=[];"
    "for(let index=Math.ceil(minimum/step-1e-9);index*step<=maximum+step*1e-9;index++)localTicks.push(Number((index*step).toPrecision(12)));"
    "if(localTicks.length>=2)return localTicks;}\n  const ticks=[];\n  const multipliers=logSpan<1?[1,1.5,2,3,4,5,6,8]:[1,2,5];",
).replace(
    "Own-claim edges (billions, log scale)",
    "Total own-claim edges from iteration 0 (billions, log scale)",
)
GRAPH = GRAPH.rsplit("\n}", 1)[0] + "\n paint();\n}\n"
HTML = '''<!doctype html><html><head><meta charset="utf-8"><title>69-claim allocation calibration</title>
<style>body{font:15px system-ui;background:#f3f6fa;color:#263549;max-width:1500px;margin:20px auto;padding:0 20px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.card{min-width:0;background:white;padding:16px;border:1px solid #dce4ed;border-radius:10px;box-shadow:0 1px 3px #172b4010}.plot-row{display:grid;grid-template-columns:42px minmax(0,1fr);align-items:stretch}.axis-y{writing-mode:vertical-rl;transform:rotate(180deg);display:flex;align-items:center;justify-content:center;text-align:center;white-space:nowrap;font-size:12px;font-weight:600;color:#465468}.axis-x{display:block;text-align:center;margin:2px 0 0 42px;font-size:12px;font-weight:600;color:#465468}.plot-row canvas{display:block;width:100%;height:310px;min-width:0}#eval-iteration,#eval-time,#eval-edges{height:390px}.eval-chart{touch-action:none;cursor:grab}.eval-chart:active{cursor:grabbing}.zoom-tools{display:flex;gap:6px;justify-content:flex-end;margin:2px 0 8px}.zoom-tools button{min-width:38px;min-height:34px;border:1px solid #cbd5e1;border-radius:6px;background:#f8fafc;color:#263549;cursor:pointer}.zoom-tools button:hover{background:#eaf2fc}.series-actions{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}.series-options{display:flex;gap:8px;flex-wrap:wrap}.series-option{display:inline-flex;align-items:center;gap:5px;padding:5px 8px;border:1px solid #dce4ed;border-radius:6px;background:white;cursor:pointer;font-size:13px}.series-swatch{width:13px;height:3px;display:inline-block}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:8px;text-align:left;border-bottom:1px solid #e4e9ef}small{color:#617083}@media(max-width:800px){.grid{grid-template-columns:1fr}.plot-row{grid-template-columns:34px minmax(0,1fr)}.axis-x{margin-left:34px}.plot-row canvas{height:280px}#eval-iteration,#eval-time,#eval-edges{height:350px}.axis-y,.axis-x{font-size:11px}}</style></head><body>
<h1>69-claim allocation screen</h1>
<p id="connection" role="status" aria-live="polite">Loading live data…</p><button id="refresh" type="button">Refresh now</button>
<h2>Live training: independent GPU screens</h2><p id="training-status"></p>
<label>Screen <select id="screen"><option value="overnight">Unit-weight overnight arms</option><option value="plateau" selected>Plateau forks and S8X2</option><option value="new">Expansion / fitting / LR arms</option><option value="stage_a">Regret-weight Stage A</option><option value="original">Original 18 arms</option><option value="all">All arms</option></select></label>
<button id="plateau-tab" type="button" aria-controls="runs">Plateau forks</button>
<label>Regret LR <select id="lr"><option value="all">All rates</option><option value="L1">1e-4</option><option value="L3">3e-4</option><option value="L6">6e-4</option><option value="L10">1e-3</option></select></label>
<details id="series-picker" open><summary>Plot series: <span id="series-count">loading</span></summary><div class="series-actions"><button id="series-recent" type="button">Current forks</button><button id="series-all" type="button">Show all</button><button id="series-none" type="button">Hide all</button></div><div id="series-options" class="series-options"></div></details>
<p>Each point is one logged iteration. Root, edge, breadth, fit-ratio and exploitability plots use logarithmic axes; microbatch and GPU plots use linear axes, with GPU/VRAM on a 0–100% scale. Lines show the full series and markers identify sampled iterations. Root counts are measured values, not controller targets.</p>
<div class="grid">
<div class="card"><h3>Total roots / iteration</h3><canvas id="train-total"></canvas></div>
<div class="card"><h3>Player 1 roots / iteration</h3><canvas id="train-player1"></canvas></div>
<div class="card"><h3>Player 2 roots / iteration</h3><canvas id="train-player2"></canvas></div>
<div class="card"><h3>Achieved own-claim edges / iteration</h3><canvas id="train-edges"></canvas></div>
<div class="card"><h3>Realized own-claim edges / root</h3><canvas id="train-breadth"></canvas></div>
<div class="card"><h3>Traversal / online fitting seconds</h3><canvas id="train-cost"></canvas></div>
<div class="card"><h3>Adaptive traversal microbatch / player</h3><canvas id="train-batch"></canvas></div>
<div class="card"><h3>GPU utilization and memory use</h3><canvas id="train-gpu"></canvas></div>
</div><p><small>Online fitting = regret + online strategy fitting for both players. The ratio excludes Q fitting, O4 refits, evaluation and checkpointing; it is not total runtime utilization. Early tree sizes can change sharply as policies learn.</small></p>
<h2>O4 depth-1 CALL-leaf evaluation (other VM)</h2><p id="eval-status"></p>
<details open><summary>Evaluator queue</summary><p id="eval-queue-count"></p><div class="card" id="eval-queue"></div></details>
<p><small>On these charts: scroll to zoom around the pointer, drag to pan, or use the buttons. Double-click or Reset to fit all data. Zoom stays in place as results refresh.</small></p>
<div class="grid"><div class="card"><h3>Discovered exploitability versus iteration</h3><div class="zoom-tools" data-chart="eval-iteration"><button type="button" data-zoom="out" aria-label="Zoom out iteration chart">−</button><button type="button" data-zoom="in" aria-label="Zoom in iteration chart">+</button><button type="button" data-zoom="reset">Reset</button></div><canvas class="eval-chart" id="eval-iteration"></canvas></div>
<div class="card"><h3>Discovered exploitability versus training minutes</h3><div class="zoom-tools" data-chart="eval-time"><button type="button" data-zoom="out" aria-label="Zoom out training-minutes chart">−</button><button type="button" data-zoom="in" aria-label="Zoom in training-minutes chart">+</button><button type="button" data-zoom="reset">Reset</button></div><canvas class="eval-chart" id="eval-time"></canvas></div>
<div class="card"><h3>Discovered exploitability versus total own-claim edges</h3><div class="zoom-tools" data-chart="eval-edges"><button type="button" data-zoom="out" aria-label="Zoom out own-claim-edges chart">−</button><button type="button" data-zoom="in" aria-label="Zoom in own-claim-edges chart">+</button><button type="button" data-zoom="reset">Reset</button></div><canvas class="eval-chart" id="eval-edges"></canvas></div></div>
<p><small>Bars are 95% Monte Carlo confidence intervals for the depth-1 responder, not bounds on exact exploitability. Nonpositive estimates cannot be displayed on a log y-axis.</small></p>
<div class="card" id="runs"></div>
<h2>Completed tiny calibration</h2><p id="status"></p>
<p>Frozen identical initial weights, Q not ready. These are calibration cases, not a learning trajectory.
Temporary fitting measures cost only; its updates are discarded. Bars show replicate ranges, not confidence intervals.</p>
<div class="grid"><div class="card"><h3>Realized tree size: own edges/root</h3><canvas id="breadth"></canvas></div>
<div class="card"><h3>What dominates: traversal/fitting seconds</h3><canvas id="cost"></canvas></div>
<div class="card"><h3>Projected roots/update for candidate budgets</h3><canvas id="roots"></canvas></div>
<div class="card"><h3>Achieved own-claim edges per case</h3><canvas id="edges"></canvas></div></div>
<p><small>All four plots use log–log axes. Projection assumes the cold measured tree distribution and a 1:4 player root ratio; later learning can change it. Costs exclude Q fitting, O4, checkpointing and evaluation; the first CUDA warm-up case is omitted from the cost chart.</small></p>
<div class="card" id="table"></div><script>
const $=id=>document.getElementById(id),fmt=(value,digits=2)=>typeof value==='number'&&Number.isFinite(value)?value.toFixed(digits):'—';
''' + GRAPH + '''
const axisLabels={
 'train-total':'Roots / iteration (log scale)',
 'train-player1':'Player 1 roots / iteration (log scale)',
 'train-player2':'Player 2 roots / iteration (log scale)',
 'train-edges':'Own-claim edges / iteration (log scale)',
 'train-breadth':'Own-claim edges / root (log scale)',
 'train-cost':'Traversal seconds / online-fit seconds (log scale)',
 'train-batch':'Traversal microbatch (root lanes)',
 'train-gpu':'GPU utilization / VRAM used (%)',
 'eval-iteration':'Discovered exploitability (log scale)',
 'eval-time':'Discovered exploitability (log scale)',
 'eval-edges':'Discovered exploitability (log scale)',
 'breadth':'Own-claim edges / root (log scale)',
 'cost':'Traversal seconds / fitting seconds (log scale)',
 'roots':'Estimated roots / update (log scale)',
 'edges':'Own-claim edges / calibration case (log scale)'
};
function addAxisLabels(){for(const [id,yLabel] of Object.entries(axisLabels)){const canvas=$(id);if(!canvas||canvas.parentElement.classList.contains('plot-row'))continue;const row=document.createElement('div'),y=document.createElement('span');row.className='plot-row';y.className='axis-y';y.textContent=yLabel;canvas.replaceWith(row);row.append(y,canvas);}}
addAxisLabels();
let current=null,busy=false,pending=false,timer=null,controller=null,lastUpdate=null,latestEvaluationByArm=new Map();
const views=new Map(),viewKey=()=>`${$('screen').value}/${$('lr').value}`;
const evalDomains=new Map(),evalPlots=new Map();
const currentForks=new Set(['S8X2_K24','S8X2_K24_B16','S8X2_K24_L1','S8X2_K24_B16_L1']);
let seriesChoices={};try{seriesChoices=JSON.parse(localStorage.getItem('cfr69-series-choices')||'{}')||{};}catch(_error){}
let availableSeries=[];
function seriesSelected(arm,screen,hasCurrent){const key=screen+'/'+arm;return Object.prototype.hasOwnProperty.call(seriesChoices,key)?seriesChoices[key]:((screen==='plateau'||screen==='all')&&hasCurrent?currentForks.has(arm):true);}
function saveSeriesChoices(){try{localStorage.setItem('cfr69-series-choices',JSON.stringify(seriesChoices));}catch(_error){}}
function renderSeriesPicker(arms,screen,hasCurrent,colors){availableSeries=arms;const options=$('series-options');options.replaceChildren();let selected=0;
 for(const arm of arms){const label=document.createElement('label'),box=document.createElement('input'),swatch=document.createElement('span'),name=document.createElement('span');label.className='series-option';box.type='checkbox';box.checked=seriesSelected(arm,screen,hasCurrent);box.dataset.arm=arm;if(box.checked)selected++;swatch.className='series-swatch';swatch.style.backgroundColor=colors[arm]||colors[arm.split('_')[0]]||'#7960a8';name.textContent=arm;label.append(box,swatch,name);options.append(label);}
 $('series-count').textContent=`${selected} of ${arms.length} shown`;$('series-recent').disabled=!hasCurrent;}
function updateSeries(choice){const screen=$('screen').value,hasCurrent=availableSeries.some(arm=>currentForks.has(arm));for(const arm of availableSeries)seriesChoices[screen+'/'+arm]=choice==='all'||choice==='recent'&&(!hasCurrent||currentForks.has(arm));saveSeriesChoices();evalDomains.clear();if(current)trainingPlots(current);}
$('series-options').addEventListener('change',event=>{if(!event.target.matches('input[data-arm]'))return;seriesChoices[$('screen').value+'/'+event.target.dataset.arm]=event.target.checked;saveSeriesChoices();evalDomains.clear();if(current)trainingPlots(current);});
for(const [id,choice] of [['series-recent','recent'],['series-all','all'],['series-none','none']])$(id).addEventListener('click',()=>updateSeries(choice));
const scaled=(value,log)=>log?Math.log10(value):value,unscaled=(value,log)=>log?10**value:value;
function evalPlotBounds(plot){const canvas=$(plot.id),left=65,top=plot.data.legendHeight||52;
 return {left,top,width:canvas.clientWidth-left-22,height:canvas.clientHeight-top-49};}
function renderEvalChart(id,data,axis,logX){
 const xvalue=item=>axis==='training_minutes'?item.training_min:axis==='iteration'?item.iteration:item.cumulative_sampled_claim_edges/1e9;
 const rows=data.matches.filter(item=>item.opponents.value&&Number.isFinite(item.opponents.value.mean)&&item.opponents.value.mean>0&&Number.isFinite(xvalue(item))&&(!logX||xvalue(item)>0));
 if(!rows.length){evalPlots.delete(id);graph(id,data,'value',true,axis,logX);return;}
 const xValues=rows.map(xvalue),yValues=rows.flatMap(item=>{const score=item.opponents.value;return [score.low,score.mean,score.high];}).filter(value=>Number.isFinite(value)&&value>0);
 const minX=Math.min(...xValues),maxX=Math.max(...xValues),minY=Math.min(...yValues),maxY=Math.max(...yValues);
 const baseX=data.xDomain||[logX?10**Math.floor(Math.log10(minX)):0,logX?Math.max(10**Math.ceil(Math.log10(maxX)),10**Math.floor(Math.log10(minX))*10):Math.max(axis==='edges'?1:30,maxX)];
 const baseY=data.yDomain||[Math.max(.0001,minY*.7),maxY*1.2];
 const key=`${viewKey()}/${id}`,stored=evalDomains.get(key),domains=stored||{x:baseX,y:baseY};
 evalPlots.set(id,{id,key,data,axis,logX,domains});
 graph(id,{...data,xDomain:domains.x,yDomain:domains.y},'value',true,axis,logX);
}
function updateEvalDomain(plot,x,y){
 if(!(x[0]<x[1]&&y[0]>0&&y[0]<y[1]&&[...x,...y].every(Number.isFinite)))return;
 evalDomains.set(plot.key,{x,y});renderEvalChart(plot.id,plot.data,plot.axis,plot.logX);
}
function zoomEval(id,factor,position){const plot=evalPlots.get(id);if(!plot)return;
 const bounds=evalPlotBounds(plot),x=plot.domains.x.map(value=>scaled(value,plot.logX)),y=plot.domains.y.map(value=>scaled(value,true));
 const fractionX=Math.max(0,Math.min(1,((position?.x??(bounds.left+bounds.width/2))-bounds.left)/bounds.width));
 const fractionY=Math.max(0,Math.min(1,((position?.y??(bounds.top+bounds.height/2))-bounds.top)/bounds.height));
 const anchorX=x[0]+fractionX*(x[1]-x[0]),anchorY=y[1]-fractionY*(y[1]-y[0]);
 updateEvalDomain(plot,x.map(value=>unscaled(anchorX+(value-anchorX)*factor,plot.logX)),y.map(value=>unscaled(anchorY+(value-anchorY)*factor,true)));
}
function resetEval(id){const plot=evalPlots.get(id);if(!plot)return;evalDomains.delete(plot.key);renderEvalChart(id,plot.data,plot.axis,plot.logX);}
let evalDrag=null;
for(const canvas of document.querySelectorAll('.eval-chart')){
 canvas.addEventListener('wheel',event=>{const plot=evalPlots.get(canvas.id);if(!plot)return;const bounds=evalPlotBounds(plot),rect=canvas.getBoundingClientRect(),x=event.clientX-rect.left,y=event.clientY-rect.top;
  if(x<bounds.left||x>bounds.left+bounds.width||y<bounds.top||y>bounds.top+bounds.height)return;
  event.preventDefault();zoomEval(canvas.id,Math.exp(Math.max(-500,Math.min(500,event.deltaY))*.0015),{x,y});},{passive:false});
 canvas.addEventListener('pointerdown',event=>{const plot=evalPlots.get(canvas.id);if(!plot)return;const bounds=evalPlotBounds(plot),rect=canvas.getBoundingClientRect(),x=event.clientX-rect.left,y=event.clientY-rect.top;
  if(x<bounds.left||x>bounds.left+bounds.width||y<bounds.top||y>bounds.top+bounds.height)return;
  evalDrag={id:canvas.id,pointerId:event.pointerId,startX:event.clientX,startY:event.clientY,plot,domains:plot.domains};canvas.setPointerCapture(event.pointerId);});
 canvas.addEventListener('pointermove',event=>{if(!evalDrag||evalDrag.id!==canvas.id||evalDrag.pointerId!==event.pointerId)return;
  const {plot,domains,startX,startY}=evalDrag,bounds=evalPlotBounds(plot),x=domains.x.map(value=>scaled(value,plot.logX)),y=domains.y.map(value=>scaled(value,true));
  const xShift=-(event.clientX-startX)/bounds.width*(x[1]-x[0]),yShift=(event.clientY-startY)/bounds.height*(y[1]-y[0]);
  updateEvalDomain(plot,x.map(value=>unscaled(value+xShift,plot.logX)),y.map(value=>unscaled(value+yShift,true)));});
 const endDrag=event=>{if(evalDrag?.pointerId===event.pointerId&&evalDrag.id===canvas.id)evalDrag=null;};
 canvas.addEventListener('pointerup',endDrag);canvas.addEventListener('pointercancel',endDrag);
 canvas.addEventListener('dblclick',()=>resetEval(canvas.id));
}
for(const toolbar of document.querySelectorAll('.zoom-tools'))toolbar.addEventListener('click',event=>{
 const action=event.target.closest('button')?.dataset.zoom;if(!action)return;
 if(action==='reset')resetEval(toolbar.dataset.chart);else zoomEval(toolbar.dataset.chart,action==='in'?.7:1/.7);
});
function setHTML(id,value){if($(id).innerHTML===value&&id!=='runs')return;$(id).innerHTML=value;if(id!=='runs')return;const table=$(id).querySelector('table');if(!table||!table.rows.length)return;const header=table.rows[0],checkpointIndex=[...header.cells].findIndex(cell=>cell.textContent.includes('Rolling checkpoint'));if(checkpointIndex<0)return;header.insertCell(checkpointIndex).textContent='Latest depth-1 CALL exploitability [95% CI]';header.insertCell(checkpointIndex+1).textContent='Eval games/seat';for(const row of [...table.rows].slice(1)){const result=latestEvaluationByArm.get(row.cells[0]?.textContent);const estimate=row.insertCell(checkpointIndex);estimate.textContent=result?`${fmt(result.exploitability_estimate,4)} [${fmt(result.low,4)}, ${fmt(result.high,4)}] · i${result.iteration??'?'} · ${result.snapshot||''}`:'pending';const games=row.insertCell(checkpointIndex+1);games.textContent=result?.games_per_seat??'—';}}
function unpack(data){if(data.training.series){data.training.rows=Object.entries(data.training.series).flatMap(([arm,points])=>points.map(point=>{const [iteration,first,second,edges,cost,batch1,batch2,gpu,memory,batchControlled,totalCumulativeEdges]=point;return {arm,iteration,roots_total:first+second,roots_player1:first,roots_player2:second,edges,edges_per_root:edges/(first+second),cost_ratio:cost,traversal_batch_player1:batch1,traversal_batch_player2:batch2,gpu_utilization_percent:gpu,gpu_memory_percent:memory,batch_controlled:batchControlled,total_cumulative_edges:totalCumulativeEdges};}));delete data.training.series;}return data;}
function trainingPlots(data){const filter=$('lr').value,screen=$('screen').value,known=new Set(data.training.summaries.map(row=>row.arm)),overnightArms=new Set(['A9_E1M_F48','A8_Q2','A7_12_12','A6_8_4','A5_L6_F48','A4_F96','A3_F48','A2_L10','A1_L6','A2_L3_FORK']),plateauArms=new Set(['C','F','D','M','L','LF','DL','D24','D10','D2M','D4M','D8M','D8M_W16','D8M_F480','D8M_L6','S8X2','S8X2_K24','S8X2_K24_EARLY','S8X2_K24_CALL2','S8X2_K24_B16','S8X2_K24_L1','S8X2_K24_B16_L1']),screenOf=arm=>plateauArms.has(arm)?'plateau':overnightArms.has(arm)?'overnight':arm.startsWith('W')?'stage_a':arm.startsWith('N')?'new':'original',inScope=arm=>known.has(arm)&&(screen==='plateau'||filter==='all'||arm.endsWith('_'+filter))&&(screen==='all'||screen===screenOf(arm)),scopeArms=[...known].filter(inScope).sort((left,right)=>Number(currentForks.has(right))-Number(currentForks.has(left))||left.localeCompare(right)),hasCurrent=scopeArms.some(arm=>currentForks.has(arm)),visible=arm=>inScope(arm)&&seriesSelected(arm,screen,hasCurrent),rows=data.training.rows.filter(row=>visible(row.arm));
renderSeriesPicker(scopeArms,screen,hasCurrent,data.colors);
const arms=[...new Set(rows.map(row=>row.arm))],colors={},dashes={};
for(const arm of arms){colors[arm]=data.colors[arm]||data.colors[arm.split('_')[0]];dashes[arm]=arm.endsWith('_L3')?[6,4]:[];}
for(const [id,field] of [['train-total','roots_total'],['train-player1','roots_player1'],['train-player2','roots_player2'],['train-edges','edges'],['train-breadth','edges_per_root'],['train-cost','cost_ratio']]){
const matches=rows.map(row=>({arm:row.arm,iteration:row.iteration,opponents:{value:{mean:row[field]}}}));
graph(id,{arms,colors,dashes,matches,pointStride:25,legendHeight:40+Math.ceil(arms.length/4)*18,emptyMessage:'Not launched / waiting for iteration logs'},'value',true,'iteration',true);}
const adaptiveRows=rows.filter(row=>row.batch_controlled&&Number.isFinite(row.traversal_batch_player1)&&Number.isFinite(row.traversal_batch_player2));
const batchArms=[...new Set(adaptiveRows.flatMap(row=>[row.arm+' · P1',row.arm+' · P2']))],batchColors={},batchDashes={};
for(const arm of batchArms){const base=arm.split(' · ')[0];batchColors[arm]=data.colors[base]||data.colors[base.split('_')[0]];batchDashes[arm]=arm.endsWith('P2')?[6,4]:[];}
const batchMatches=adaptiveRows.flatMap(row=>[1,2].map(player=>({arm:row.arm+' · P'+player,iteration:row.iteration,opponents:{value:{mean:row['traversal_batch_player'+player]}}})));
const maxBatch=Math.max(1,...batchMatches.map(row=>row.opponents.value.mean));
graph('train-batch',{arms:batchArms,colors:batchColors,dashes:batchDashes,matches:batchMatches,pointStride:10,legendHeight:40+Math.ceil(batchArms.length/3)*18,yDomain:[0,maxBatch*1.1],emptyMessage:'Adaptive controller not started yet'},'value',false,'iteration',false);
const gpuRows=rows.filter(row=>Number.isFinite(row.gpu_utilization_percent));
const gpuMatches=gpuRows.flatMap(row=>['GPU utilization %','VRAM used %'].map((label,index)=>({arm:row.arm+' · '+label,iteration:row.iteration,opponents:{value:{mean:index?row.gpu_memory_percent:row.gpu_utilization_percent}}})));
const gpuArms=[...new Set(gpuMatches.map(row=>row.arm))],gpuColors={},gpuDashes={};for(const arm of gpuArms){const base=arm.split(' · ')[0];gpuColors[arm]=data.colors[base]||data.colors[base.split('_')[0]];gpuDashes[arm]=arm.endsWith('VRAM used %')?[6,4]:[];}
graph('train-gpu',{arms:gpuArms,colors:gpuColors,dashes:gpuDashes,matches:gpuMatches,pointStride:1,legendHeight:40+Math.ceil(gpuArms.length/3)*18,yDomain:[0,100],emptyMessage:'GPU telemetry appears after the next arm starts'},'value',false,'iteration',false);
$('training-status').textContent=`${data.training.status} · ${data.training.arms_with_logs}/${data.training.summaries.length} arms with logs · ${data.training.rows.length} logged iterations`;
const rotation=data.training.rotation;
if(rotation.status)$('training-status').textContent+=` · rotation ${rotation.status} · active ${rotation.active_arm||'none'} · block target ${rotation.block_target_iteration||'—'}${rotation.error?' · '+rotation.error:''}`;
for(const extra of data.training.extra_rotations||[])$('training-status').textContent+=` · second GPU ${extra.status||'waiting'} · active ${extra.active_arm||'none'} · block ${extra.block_target_iteration||'—'}${extra.error?' · '+extra.error:''}`;
const evaluation=data.training.evaluation,allResults=evaluation.results.filter(row=>inScope(row.arm)),results=allResults.filter(row=>visible(row.arm));
latestEvaluationByArm=new Map();
for(const result of allResults){const previous=latestEvaluationByArm.get(result.arm);if(!previous||(result.iteration??-1)>(previous.iteration??-1)||((result.iteration??-1)===(previous.iteration??-1)&&(result.training_min??-1)>(previous.training_min??-1)))latestEvaluationByArm.set(result.arm,result);}
const evalArms=[...new Set(results.map(row=>row.arm))];
for(const arm of evalArms){colors[arm]=data.colors[arm]||data.colors[arm.split('_')[0]];dashes[arm]=arm.endsWith('_L3')?[6,4]:[];}
const matches=results.map(row=>({arm:row.arm,iteration:row.iteration,training_min:row.training_min,opponents:{value:{mean:row.exploitability_estimate,low:row.low,high:row.high}}}));
const plateauView=screen==='plateau'&&results.length>0;
const plottedResults=results.filter(row=>Number.isFinite(row.exploitability_estimate)&&row.exploitability_estimate>0);
const plotDomain=(field,minimumPad)=>{const values=plottedResults.map(row=>row[field]).filter(Number.isFinite);if(!values.length)return;const pad=Math.max(minimumPad,(Math.max(...values)-Math.min(...values))*.05);return [Math.max(0,Math.min(...values)-pad),Math.max(...values)+pad];};
const positiveBand=matches.flatMap(row=>[row.opponents.value.low,row.opponents.value.mean,row.opponents.value.high]).filter(value=>Number.isFinite(value)&&value>0);
const yDomain=plateauView&&positiveBand.length?[Math.max(.0001,Math.min(...positiveBand)*.97),Math.max(...positiveBand)*1.03]:undefined;
for(const [id,axis,logX,field,pad] of [['eval-iteration','iteration',!plateauView,'iteration',250],['eval-time','training_minutes',false,'training_min',5]])renderEvalChart(id,{arms:evalArms,colors,dashes,matches,legendHeight:40+Math.ceil(evalArms.length/4)*18,xDomain:plateauView?plotDomain(field,pad):undefined,yDomain,hideReferences:plateauView,emptyMessage:'Waiting for O4 policies and depth-1 scores'},axis,logX);
const edgeRowsByArm=new Map();
for(const [arm,origin] of Object.entries(data.training.fork_edge_origins||{})){
 if(origin.iteration>=30000&&origin.total_edges>0)edgeRowsByArm.set(arm,[{arm,iteration:origin.iteration,total_cumulative_edges:origin.total_edges}]);
}
for(const row of data.training.rows.filter(item=>Number.isFinite(item.total_cumulative_edges)&&item.total_cumulative_edges>0).sort((a,b)=>a.iteration-b.iteration)){
 if(!edgeRowsByArm.has(row.arm))edgeRowsByArm.set(row.arm,[]);
 edgeRowsByArm.get(row.arm).push(row);
}
const edgeAt=(arm,iteration)=>{const candidates=edgeRowsByArm.get(arm)||[];let low=0,high=candidates.length-1,best=null;while(low<=high){const middle=(low+high)>>1;if(candidates[middle].iteration<=iteration){best=candidates[middle];low=middle+1;}else high=middle-1;}return best?.total_cumulative_edges;};
const edgeMatches=results.filter(row=>row.iteration>=30000).map(row=>({arm:row.arm,iteration:row.iteration,
 cumulative_sampled_claim_edges:edgeAt(row.arm,row.iteration),
 opponents:{value:{mean:row.exploitability_estimate,low:row.low,high:row.high}}}))
 .filter(row=>Number.isFinite(row.cumulative_sampled_claim_edges)&&row.cumulative_sampled_claim_edges>0);
const edgeBillions=edgeMatches.map(row=>row.cumulative_sampled_claim_edges/1e9);
const edgeDomain=edgeBillions.length?[Math.min(...edgeBillions)*.95,Math.max(...edgeBillions)*1.05]:undefined;
renderEvalChart('eval-edges',{arms:evalArms,colors,dashes,matches:edgeMatches,legendHeight:40+Math.ceil(evalArms.length/4)*18,
 xDomain:edgeDomain,yDomain,hideReferences:true,pointStride:1,
 emptyMessage:'Waiting for evaluations from iteration 30k onward'},'edges',true);
$('eval-status').textContent=`Evaluator: ${evaluation.status.status||'waiting'} · focus ${evaluation.status.focus_arms?.join(', ')||'all arms'} · active ${evaluation.status.arm||'none'} / ${evaluation.status.snapshot||'—'} · ${evaluation.status.games_per_seat||0} games/seat · publisher ${data.training.publisher.status||'not started'}`;
if(data.training.publisher.status==='uploading')$('eval-status').textContent+=` ${data.training.publisher.arm}/${data.training.publisher.snapshot} (${fmt((data.training.publisher.bytes||0)/1048576,1)} MiB)`;
const queue=evaluation.status.queue||{count:0,items:[]},active=evaluation.status;
$('eval-queue-count').textContent=`${queue.count||0} queued snapshot stages · ordered by evaluator priority · scope: ${(active.focus_arms||[]).join(', ')||'all arms'}`;
const queueRows=(queue.items||[]).map((item,index)=>{const isActive=item.arm===active.arm&&item.snapshot===active.snapshot;const completed=isActive?(active.games_per_seat??item.completed):(item.completed||0);const target=isActive?(active.stage_target??item.target):item.target;return `<tr${isActive?' style="background:#eaf4ff;font-weight:600"':''}><td>${isActive?'▶':index+1}</td><td>${item.arm}</td><td>${item.snapshot}</td><td>${completed}</td><td>${target||'—'}</td><td>${item.stage==='continuous'?'continuous extension':`stage ${item.stage}`}${isActive?' · active':''}</td></tr>`;});
setHTML('eval-queue',queueRows.length?`<table><tr><th>Order</th><th>Arm</th><th>Snapshot</th><th>Games/seat</th><th>Next target</th><th>Queue stage</th></tr>${queueRows.join('')}</table>`:'Queue inventory not reported yet; waiting for evaluator status.');
setHTML('runs','<table><tr><th>Arm</th><th>GPU screen</th><th>Recipe</th><th>Status</th><th>Iteration / next fits</th><th>Microbatch</th><th>Training min</th><th>Rolling checkpoint GiB</th></tr>'+data.training.summaries.filter(row=>visible(row.arm)).map(row=>`<tr><td>${row.arm}</td><td>${row.screen||'original'}</td><td>${row.recipe||'—'}</td><td>${row.status}</td><td>${row.iteration||0}${row.active&&row.next_o4_snapshot_iteration!=null?`<br><small>${row.status==='fitting_o4'?'O4 fitting now':'next O4 / snapshot i'+row.next_o4_snapshot_iteration+' (+'+(row.next_o4_snapshot_iteration-row.iteration)+')'}</small>`:''}${row.active&&row.next_q_fit_iteration!=null?`<br><small>next Q fit i${row.next_q_fit_iteration}</small>`:''}</td><td>${row.traversal_batch_size||'—'}</td><td>${fmt(row.measured_training_s/60,1)}</td><td>${fmt(row.checkpoint_gib,2)}</td></tr>`).join('')+'</table>');
}
let calibrationSignature=null;
function calibrationPlots(data,force=false){const signature=JSON.stringify([data.charts,data.summary]);if(!force&&signature===calibrationSignature)return;calibrationSignature=signature;
$('status').textContent=`${data.status} · case ${data.case}/${data.case_count} · active ${data.active_arm||'none'} · ${fmt(data.wall_s,1)} seconds`;
for(const [id,key] of [['breadth','breadth'],['cost','cost'],['edges','edges']])graph(id,{arms:data.arms,colors:data.colors,matches:data.charts[key]},'value',true,'roots',true);
graph('roots',{arms:data.arms,colors:data.colors,matches:data.charts.roots},'value',true,'edge_budget',true);
setHTML('table','<table><tr><th>Arm</th><th>Own-claim schedule</th><th>Edges/root (largest tested roots)</th><th>Projected roots at 100k edges</th><th>Failed cases</th></tr>'+data.summary.map(row=>`<tr><td>${row.arm}</td><td>${row.schedule}</td><td>${fmt(row.breadth,1)}</td><td>${fmt(row.roots100k,0)}</td><td>${row.failed}</td></tr>`).join('')+'</table>');
}
async function refresh(force=false){clearTimeout(timer);if(busy){if(force){pending=true;controller.abort();}return;}
busy=true;$('refresh').disabled=true;const key=viewKey(),cached=views.get(key);controller=new AbortController();
const timeout=setTimeout(()=>controller.abort(),90000);$('connection').textContent=lastUpdate?`Updating… showing data from ${lastUpdate}`:'Loading live data…';
try{const query=new URLSearchParams({screen:$('screen').value,lr:$('lr').value,format:'compact'}),headers=cached?.etag?{'If-None-Match':cached.etag}:{};
const response=await fetch('/data.json?'+query,{cache:'no-store',headers,signal:controller.signal});
if(response.status!==304&&!response.ok)throw new Error(`HTTP ${response.status}`);
const data=response.status===304?cached.data:unpack(await response.json());
views.set(key,{data,etag:response.headers.get('ETag')||cached?.etag});
if(key===viewKey()){if(response.status!==304||current!==data){current=data;trainingPlots(data);calibrationPlots(data);}
lastUpdate=new Date().toLocaleTimeString();$('connection').textContent=`Live · updated ${lastUpdate} · refresh every 30 seconds`;}
}catch(error){if(!pending)$('connection').textContent=`${current?'Keeping previous charts':'Waiting for live data'} · ${error.name==='AbortError'?'connection timed out':error.message} · retrying`;
}finally{clearTimeout(timeout);busy=false;$('refresh').disabled=false;const immediate=pending;pending=false;timer=setTimeout(()=>refresh(),immediate?0:30000);}}
function changeView(){const cached=views.get(viewKey());if(cached){current=cached.data;trainingPlots(current);}refresh(true);}
$('lr').addEventListener('change',changeView);$('screen').addEventListener('change',changeView);
$('plateau-tab').addEventListener('click',()=>{$('screen').value='plateau';$('lr').value='all';changeView();});
$('refresh').addEventListener('click',()=>refresh(true));
let resizeTimer=null;window.addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>{if(current){trainingPlots(current);calibrationPlots(current,true);}},150);});
document.addEventListener('visibilitychange',()=>{if(!document.hidden)refresh();});
refresh();
</script></body></html>'''


_training_log_cache = {}


def training_payload(root):
    state_path = root / "screen_status.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    recipes = state.get("arms") or {f"{arm}_{suffix}": {} for arm in list(COLORS)[:9] for suffix in ("L1", "L3")}
    if (root / "A2_L10").is_dir() and (root / "A3_F48").is_dir():
        recipe_path = Path(__file__).with_name("cfr69_unit_weight_overnight_arms.json")
        if recipe_path.exists():
            recipes = json.loads(recipe_path.read_text(encoding="utf-8"))
    rows = []
    arms = set()
    warnings = []
    for path in sorted(root.glob("*/training.jsonl")):
        arm = path.parent.name
        if arm not in recipes:
            continue
        signature = (path.stat().st_size, path.stat().st_mtime_ns)
        cached = _training_log_cache.get(path)
        if cached is not None and cached[0] == signature:
            rows.extend(cached[1])
            warnings.extend(cached[2])
            if cached[1]:
                arms.add(arm)
            continue
        file_rows = []
        file_warnings = []
        lines = path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    file_warnings.append(f"{arm}: invalid JSON at line {index + 1}")
                continue
            counts = record.get("roots_by_player")
            edges = record.get("action_sampling", {}).get("sampled_claim_edges")
            iteration = record.get("iteration")
            if not isinstance(counts, list) or len(counts) != 2:
                continue
            if not all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0
                       for value in [*counts, edges, iteration]):
                continue
            timing = record.get("timing", {})
            fitting = timing.get("regret_training_s", 0) + timing.get("strategy_training_s", 0)
            traversal = timing.get("traversal_s", 0)
            cost = traversal / fitting if fitting > 0 and math.isfinite(fitting) and math.isfinite(traversal) else None
            batches = record.get("traversal_batches_by_player")
            batch_controlled = isinstance(batches, list) and len(batches) == 2
            if not batch_controlled:
                fallback = record.get("traversal_batch_size")
                batches = [fallback, fallback]
            gpu_used = record.get("gpu_memory_used_mib")
            gpu_total = record.get("gpu_memory_total_mib")
            gpu_memory_percent = (100 * gpu_used / gpu_total
                                  if isinstance(gpu_used, (int, float)) and isinstance(gpu_total, (int, float)) and gpu_total > 0
                                  else None)
            cumulative_edges = record.get("cumulative_sampled_claim_edges")
            if not isinstance(cumulative_edges, (int, float)) or not math.isfinite(cumulative_edges) or cumulative_edges <= 0:
                cumulative_edges = None
            file_rows.append({"arm": arm, "iteration": iteration, "roots_total": sum(counts),
                         "roots_player1": counts[0], "roots_player2": counts[1], "edges": edges,
                         "total_cumulative_edges": cumulative_edges,
                         "edges_per_root": edges / sum(counts), "cost_ratio": cost,
                         "traversal_batch_player1": batches[0], "traversal_batch_player2": batches[1],
                         "batch_controlled": batch_controlled,
                         "gpu_utilization_percent": record.get("gpu_utilization_percent"),
                         "gpu_memory_percent": gpu_memory_percent})
            arms.add(arm)
        rows.extend(file_rows)
        warnings.extend(file_warnings)
        _training_log_cache[path] = (signature, file_rows, file_warnings)
    def read(path, default):
        return json.loads(path.read_text()) if path.exists() else default
    summaries = []
    sizes = read(root / "checkpoint_sizes.json", {})
    for name, recipe in recipes.items():
        directory = root / name
        summary = read(directory / "summary.json", {"status": "queued"})
        active = state.get("active_arm") == name and state.get("status") == "running"
        if active and summary.get("status") not in ("fitting_o4", "failed"):
            summary = {**summary, "status": "running"}
        iteration = summary.get("iteration")
        cadence = recipe.get("snapshot_iterations", state.get("snapshot_iterations"))
        next_snapshot = None
        if active and isinstance(iteration, int) and isinstance(cadence, int) and cadence > 0:
            next_snapshot = iteration if summary.get("status") == "fitting_o4" else (iteration // cadence + 1) * cadence
            first_snapshot = recipe.get("first_snapshot_iteration")
            if isinstance(first_snapshot, int) and first_snapshot > iteration:
                next_snapshot = min(next_snapshot, first_snapshot)
        checkpoint = directory / "latest_checkpoint.pt.zst"
        if not checkpoint.exists():
            checkpoint = directory / "latest_checkpoint.pt.gz"
        schedule = recipe.get("schedule", [])
        description = f"full/{recipe['fraction']:.0%} remaining" if recipe.get("fraction") else "full/" + "/".join(map(str, schedule[1:]))
        controller_batches = summary.get("traversal_batch_controller", {}).get("batches")
        batch_label = (f"{controller_batches[0]} / {controller_batches[1]}" if isinstance(controller_batches, list) and len(controller_batches) == 2
                       else summary.get("traversal_batch_size", recipe.get("microbatch", "—")))
        summaries.append({**summary, "active": active, "next_o4_snapshot_iteration": next_snapshot,
                          "traversal_batch_size": batch_label,
                          "arm": name, "screen": training_screen(name),
                          "recipe": description + f"; {recipe.get('steps', 24)} regret / {recipe.get('strategy_steps', 6)} strategy steps; regret batch {recipe.get('regret_batch_size', 4096):,}; {recipe.get('edge_target', 200000):,} edges/update; LR {recipe.get('lr', 0):g}; weight {recipe.get('regret_record_weighting', 'inverse_path')}",
                          "checkpoint_gib": checkpoint.stat().st_size / 1024**3 if checkpoint.exists() else sizes.get(name, 0)})
    fork_edge_origins = {}
    for arm, recipe in recipes.items():
        fork_from = recipe.get("fork_from")
        if not fork_from:
            continue
        source_path = Path(fork_from)
        if not source_path.is_absolute():
            source_path = Path.cwd() / source_path
        summary_path = source_path / "summary.json"
        if not summary_path.exists():
            continue
        source_summary = json.loads(summary_path.read_text())
        source_iteration = source_summary.get("iteration")
        source_edges = source_summary.get("cumulative_sampled_claim_edges")
        if isinstance(source_iteration, (int, float)) and isinstance(source_edges, (int, float)):
            fork_edge_origins[arm] = {"iteration": source_iteration, "total_edges": source_edges}
    return {"status": "Iteration logs available (not a process-health check)" if rows else "Not launched",
            "rows": rows, "arms_with_logs": len(arms), "warnings": warnings, "summaries": summaries,
            "fork_edge_origins": fork_edge_origins,
            "rotation": read(root / "screen_status.json", {}),
            "publisher": read(root / "publisher_status.json", {}),
            "evaluation": read(root / "depth1_results.json", {"status": {}, "results": []})}


def payload(path, training_root=None, extra_training_roots=()):
    data = json.loads(path.read_text()) if path.exists() else {"status": "waiting", "arms": {}, "rows": []}
    charts = {key: [] for key in ("breadth", "cost", "roots", "edges")}
    groups = defaultdict(list)
    for row in data["rows"]:
        if row["status"] == "complete":
            groups[row["arm"], row["roots_total"]].append(row)
    for (arm, roots), rows in sorted(groups.items()):
        for key, field in (("breadth", "edges_per_root"), ("cost", "cost_ratio"), ("edges", "edges")):
            values = [row[field] for row in rows if key != "cost" or not row.get("timing_warmup", False)]
            if not values:
                continue
            charts[key].append({"arm": arm, "roots_total": roots,
                                "opponents": {"value": {"mean": mean(values), "low": min(values), "high": max(values)}}})
    summary = []
    for arm, schedule in data["arms"].items():
        counts = [count for candidate, count in groups if candidate == arm]
        breadth = mean(row["edges_per_root"] for row in groups[arm, max(counts)]) if counts else None
        if breadth:
            for budget in (100000, 200000, 500000):
                charts["roots"].append({"arm": arm, "edge_budget": budget,
                                       "opponents": {"value": {"mean": budget / breadth}}})
        summary.append({"arm": arm, "schedule": "full/" + "/".join(map(str, schedule[1:])) + "/…",
                        "breadth": breadth, "roots100k": 100000 / breadth if breadth else None,
                        "failed": sum(row["arm"] == arm and row["status"] != "complete" for row in data["rows"])})
    training = training_payload(training_root or path.parent / "runs")
    training["extra_rotations"] = []
    for root in extra_training_roots:
        if not root.exists():
            continue
        extra = training_payload(root)
        if extra["fork_edge_origins"]:
            add_total_cumulative_edges(extra["rows"], extra["fork_edge_origins"])
            training.setdefault("fork_edge_origins", {}).update(extra["fork_edge_origins"])
        training["rows"].extend(extra["rows"])
        training["summaries"].extend(extra["summaries"])
        training["arms_with_logs"] += extra["arms_with_logs"]
        training["warnings"].extend(extra["warnings"])
        training["extra_rotations"].append(extra["rotation"])
        results = {(row["arm"], row["snapshot"]): row for row in training["evaluation"]["results"]}
        results.update({(row["arm"], row["snapshot"]): row for row in extra["evaluation"]["results"]})
        training["evaluation"]["results"] = list(results.values())
        if extra["evaluation"].get("status"):
            training["evaluation"]["status"] = extra["evaluation"]["status"]
        if extra["publisher"].get("status"):
            training["publisher"] = extra["publisher"]
    return {**{key: value for key, value in data.items() if key != "rows"},
            "arms": list(data["arms"]), "charts": charts, "summary": summary, "colors": COLORS,
            "training": training}


class DashboardResponses:
    def __init__(self, provider, interval=10):
        self.provider = provider
        self.interval = interval
        self.lock = threading.Lock()
        self.loaded_at = None
        self.data = None
        self.responses = {}

    def get(self, screen="all", rate="all", compact=False):
        with self.lock:
            now = time.monotonic()
            if self.loaded_at is None or now - self.loaded_at >= self.interval:
                self.data = self.provider()
                self.loaded_at = time.monotonic()
                self.responses.clear()
            key = screen, rate, compact
            if key not in self.responses:
                training = self.data["training"]
                rows = [row for row in training["rows"]
                        if (screen == "all" or screen == training_screen(row["arm"]))
                        and (screen == "plateau" or rate == "all" or row["arm"].endswith("_" + rate))]
                selected = {**self.data, "training": {**training, "rows": rows}}
                if compact:
                    series = defaultdict(list)
                    for row in rows:
                        series[row["arm"]].append([row["iteration"], row["roots_player1"], row["roots_player2"], row["edges"], row["cost_ratio"], row.get("traversal_batch_player1"), row.get("traversal_batch_player2"), row.get("gpu_utilization_percent"), row.get("gpu_memory_percent"), row.get("batch_controlled", False), row.get("total_cumulative_edges")])
                    for arm, points in series.items():
                        stride = max(1, math.ceil(len(points) / 100))
                        sampled = points[::stride]
                        if sampled[-1] is not points[-1]:
                            sampled.append(points[-1])
                        series[arm] = sampled
                    selected["training"].pop("rows")
                    selected["training"]["series"] = dict(series)
                body = json.dumps(selected, allow_nan=False, separators=(",", ":")).encode()
                etag = '"' + hashlib.sha256(body).hexdigest() + '"'
                self.responses[key] = body, gzip.compress(body, compresslevel=6, mtime=0), etag
            return self.responses[key]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18783)
    parser.add_argument("--training-root", type=Path)
    parser.add_argument("--extra-training-root", type=Path, action="append", default=[])
    args = parser.parse_args()
    responses = DashboardResponses(lambda: payload(args.root / "calibration.json", args.training_root, args.extra_training_root))
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            url = urlsplit(self.path)
            compressed = False
            etag = None
            if url.path == "/data.json":
                query = parse_qs(url.query)
                screen = query.get("screen", ["all"])[0]
                rate = query.get("lr", ["all"])[0]
                format_name = query.get("format", ["full"])[0]
                if screen not in ("all", "original", "new", "stage_a", "overnight", "plateau") or rate not in ("all", "L1", "L3", "L6", "L10") or format_name not in ("full", "compact"):
                    self.send_error(400, "Unknown screen or learning-rate filter")
                    return
                body, encoded, etag = responses.get(screen, rate, format_name == "compact")
                if self.headers.get("If-None-Match") == etag:
                    self.send_response(304)
                    self.send_header("ETag", etag)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if "gzip" in self.headers.get("Accept-Encoding", ""):
                    body = encoded
                    compressed = True
            elif url.path == "/":
                body = HTML.encode()
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json" if url.path == "/data.json" else "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Vary", "Accept-Encoding")
            if compressed:
                self.send_header("Content-Encoding", "gzip")
            if etag:
                self.send_header("ETag", etag)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
        def log_message(self, *args):
            pass
    class DashboardServer(ThreadingHTTPServer):
        allow_reuse_address = True

    DashboardServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
