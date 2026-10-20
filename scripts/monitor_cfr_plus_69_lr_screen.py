#!/usr/bin/env python3
"""Single read-only dashboard for 69-claim LR forks and match evaluation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
from urllib.parse import urlsplit

from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_cfr_plus_69_match_queue import candidates, read_result_rows, result_path


COLORS = {"L1": "#505050", "L3": "#b18a00", "L10": "#cc79a7",
          "E42": "#0072b2", "E82": "#d55e00", "E43": "#009e73", "E20": "#9b59b6"}


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def confidence(scores: list[float]) -> dict | None:
    if not scores:
        return None
    center = mean(scores)
    if len(scores) < 2:
        return {"mean": center, "low": None, "high": None, "reps": 1}
    half = float(t.ppf(0.975, len(scores) - 1) * stdev(scores) / math.sqrt(len(scores)))
    return {"mean": center, "low": center - half, "high": center + half,
            "reps": len(scores)}


def payload(root: Path) -> dict:
    policies = candidates(root)
    recovered_edges = read_json(root / "snapshot_edge_totals.json", {})
    matches = []
    arms = set()
    for item in policies:
        arm, snapshot = item["arm"], item["snapshot"]
        arms.add(arm)
        opponent_rows = {
            name: read_result_rows(result_path(root, arm, snapshot, name))
            for name in ("J", "S", "H")
        }
        estimates = {
            name: confidence([row["score"] for _, row in sorted(rows.items())])
            for name, rows in opponent_rows.items()
        }
        common = sorted(set(opponent_rows["J"]) & set(opponent_rows["S"]))
        panel = confidence([
            0.5 * (opponent_rows["J"][rep]["score"]
                   + opponent_rows["S"][rep]["score"])
            for rep in common
        ])
        edges = item["metadata"].get("cumulative_sampled_claim_edges")
        recovered = recovered_edges.get(arm, {}).get(snapshot, {})
        if edges is None and recovered.get("iteration") == item["metadata"].get("iteration"):
            edges = recovered.get("cumulative_sampled_claim_edges")
        matches.append({"arm": arm, "snapshot": snapshot,
                        "training_min": item["metadata"].get("measured_training_min"),
                        "iteration": item["metadata"].get("iteration"),
                        "cumulative_sampled_claim_edges": edges,
                        "opponents": estimates, "panel": panel})
    matches.sort(key=lambda row: (row["arm"], row["snapshot"]))
    by_key = {(row["arm"], row["snapshot"]): row for row in matches}
    for row in matches:
        reference_arm = "E42" if row["arm"].startswith("E") else "L3"
        row["reference_arm"] = reference_arm
        reference = by_key.get((reference_arm, row["snapshot"]))
        if reference is None or row["arm"] == reference_arm:
            row["delta_vs_L3"] = None
            continue
        paired_opponents = {}
        for opponent in ("J", "S"):
            own = read_result_rows(result_path(root, row["arm"], row["snapshot"], opponent))
            other = read_result_rows(result_path(root, reference_arm, row["snapshot"], opponent))
            paired_opponents[opponent] = {
                replicate: own[replicate]["score"] - other[replicate]["score"]
                for replicate in own.keys() & other.keys()
            }
        common = sorted(set(paired_opponents["J"]) & set(paired_opponents["S"]))
        row["delta_vs_L3"] = confidence([
            0.5 * (paired_opponents["J"][replicate] + paired_opponents["S"][replicate])
            for replicate in common
        ])
    training = {}
    for file in (root / "training").glob("*.json"):
        arm = file.stem
        arms.add(arm)
        training[arm] = read_json(file, {})
    edge_bundle = read_json(root / "edge_status_bundle.json", {})
    for arm, status in edge_bundle.get("training", {}).items():
        arms.add(arm)
        training[arm] = status
    evaluator = read_json(root / "evaluator_state.json", {})
    continuation = read_json(
        root / "continuation_status.json",
        read_json(root / "continuation_plan.json", {}),
    )
    try:
        stamp = datetime.fromisoformat(evaluator["updated_utc"])
        evaluator["age_s"] = (datetime.now(timezone.utc) - stamp).total_seconds()
    except (KeyError, ValueError):
        evaluator["age_s"] = None
    call_results = [read_json(path, {}) for path in (root / "depth1_call").glob("*/*/summary.json")]
    call_by_key = {(row.get("arm"), row.get("snapshot")): row for row in call_results}
    for row in matches:
        row["depth1_call"] = call_by_key.get((row["arm"], row["snapshot"]))
    return {"arms": sorted(arms), "training": training, "matches": matches,
            "evaluator": evaluator, "continuation": continuation, "colors": COLORS,
            "edge_allocation": edge_bundle.get("rotation", {}),
            "value_pilot": read_json(root.parent / "cfr69_depth1_value_pilot" / "status.json", {}),
            "depth1_call": {"status": read_json(root / "depth1_call/status.json", {}),
                            "results": call_results}}


HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>69-claim LR screen</title><style>
:root{font-family:system-ui,sans-serif;color:#1b2b3b;background:#f3f6fa}
body{max-width:1440px;margin:20px auto;padding:0 20px}h1{margin-bottom:4px}
.muted{font-size:13px;color:#617083}.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.card{background:#fff;border:1px solid #dce4ed;border-radius:10px;padding:15px;margin:10px 0}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
canvas{display:block;width:100%;height:285px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:8px;text-align:left;border-bottom:1px solid #e7edf2}th{color:#516071;font-size:13px}
.good{color:#0d7658}.warn{color:#af5f12}.bad{color:#b53737}
@media(max-width:880px){.cards,.grid{grid-template-columns:1fr}}
</style></head><body>
<h1>69-claim regret LR screen</h1>
<div class="muted">O4 average matches; shaded bands and capped bars show 95% confidence intervals. Lower LR names identify fixed rates, not exploitability. Refreshes in place every 10 seconds.</div>
<div class="card" id="evaluator">Waiting for evaluator.</div>
<div class="card" id="continuation">Continuation stage: waiting for selection.</div>
<div class="card" id="edgeRotation">Edge allocation: not started.</div>
<div class="card">Show <select id="experimentFilter"><option value="edge" selected>Edge-allocation arms</option><option value="context">Edge arms + historical L1</option><option value="lr">LR screen</option><option value="all">All experiments</option></select></div>
<div class="card" id="valuePilot">Depth-one continuation pilot: preparing.</div>
<div class="cards" id="trainers"></div>
<div class="grid">
 <div class="card"><h3>Win rate against June 240m (95% CI)</h3><canvas id="chartJ"></canvas></div>
 <div class="card"><h3>Win rate against sparse 420m (95% CI)</h3><canvas id="chartS"></canvas></div>
</div>
<div class="grid">
 <div class="card"><h3>Win rate versus cumulative own-claim edges: J</h3><canvas id="chartEdgesJ"></canvas></div>
 <div class="card"><h3>Win rate versus cumulative own-claim edges: S</h3><canvas id="chartEdgesS"></canvas></div>
</div>
<div class="grid">
 <div class="card"><h3>Win rate versus CFR+ iteration: J</h3><canvas id="chartIterJ"></canvas></div>
 <div class="card"><h3>Win rate versus CFR+ iteration: S</h3><canvas id="chartIterS"></canvas></div>
</div>
<div class="card" id="callQueue">Depth-one CALL queue: waiting.</div>
<div class="grid">
 <div class="card"><h3>Depth-one CALL discovered exploitability (log y, 95% CI)</h3><canvas id="chartBR"></canvas></div>
 <div class="card"><h3>Depth-one CALL versus iteration (log–log, 95% CI)</h3><canvas id="chartBRIter"></canvas></div>
 <div class="card"><h3>Depth-one CALL versus cumulative own-claim edges (log–log, 95% CI)</h3><canvas id="chartBREdges"></canvas></div>
 <div class="card"><h3>Panel strength versus discovered exploitability</h3><canvas id="chartBRPanel"></canvas></div>
</div>
<div class="muted">BR y-axes are logarithmic: lower is better; panel win rate is higher-is-better. Nonpositive estimates are retained in the table but omitted from log plots. Intervals crossing zero are clipped visually; full intervals remain in the table. Dashed BR lines show the saved J/S references, not equilibrium thresholds.</div>
<div class="card"><h3>Saved policies and evaluation</h3><div id="results">Waiting for policies.</div></div>
<div class="muted" id="updated"></div>
<script>
const $=id=>document.getElementById(id);
const fmt=(value,digits=2)=>typeof value==='number'&&Number.isFinite(value)?value.toFixed(digits):'—';
const esc=value=>String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
function axisTicks(minimum,maximum,logarithmic,target=5){
 if(logarithmic){
  const ticks=[];
  const multipliers=Math.log10(maximum/minimum)<1?[1,1.5,2,3,4,5,6,8]:[1,2,5];
  for(let exponent=Math.floor(Math.log10(minimum));exponent<=Math.ceil(Math.log10(maximum));exponent++){
   for(const multiplier of multipliers){const value=multiplier*10**exponent;if(value>=minimum&&value<=maximum)ticks.push(value);}
  }
  const stride=Math.max(1,Math.ceil(ticks.length/target));
  return ticks.filter((value,index)=>index%stride===0);
 }
 const rough=(maximum-minimum)/target,power=10**Math.floor(Math.log10(rough));
 const step=([1,2,2.5,5,10].find(value=>value*power>=rough)||10)*power;
 const ticks=[];
 for(let index=Math.ceil(minimum/step-1e-9);index*step<=maximum+step*1e-9;index++)ticks.push(Number((index*step).toPrecision(12)));
 return ticks;
}
function tickLabel(value){return Number(value.toPrecision(3)).toLocaleString('en-US',{maximumFractionDigits:6});}
function graph(id,data,opponent,logarithmic=false,axis='minutes',logarithmicX=false){
 const c=$(id),dpr=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;
 c.width=Math.round(w*dpr);c.height=Math.round(h*dpr);
 const ctx=c.getContext('2d');ctx.scale(dpr,dpr);ctx.clearRect(0,0,w,h);
 const xvalue=item=>axis==='training_minutes'?item.training_min:axis==='roots'?item.roots_total:axis==='edge_budget'?item.edge_budget:axis==='panel'?item.panel?.mean:axis==='iteration'?item.iteration:axis==='edges'?(typeof item.cumulative_sampled_claim_edges==='number'?item.cumulative_sampled_claim_edges/1e9:NaN):Number.parseInt(item.snapshot,10);
 const series=data.matches.filter(item=>item.opponents[opponent]&&Number.isFinite(item.opponents[opponent].mean)&&Number.isFinite(xvalue(item))&&(!logarithmic||item.opponents[opponent].mean>0)&&(!logarithmicX||xvalue(item)>0));
 const left=65,right=22,top=data.legendHeight||52,bottom=49,pw=w-left-right,ph=h-top-bottom;
 ctx.font='12px system-ui';ctx.strokeStyle='#dce4ed';ctx.fillStyle='#607083';
 if(!series.length){ctx.fillText(data.emptyMessage||'Waiting for matches',left+10,top+35);return;}
 const minimum=values=>values.reduce((result,value)=>Math.min(result,value),Infinity),maximum=values=>values.reduce((result,value)=>Math.max(result,value),-Infinity);
 const xmin=data.xDomain?.[0]??(logarithmicX?10**Math.floor(Math.log10(minimum(series.map(xvalue)))):0);
 const xmax=data.xDomain?.[1]??(logarithmicX?Math.max(xmin*10,10**Math.ceil(Math.log10(maximum(series.map(xvalue))))):Math.max(axis==='panel'?.5:axis==='edges'?1:30,maximum(series.map(xvalue))));
 const scores=series.flatMap(item=>[item.opponents[opponent].low,item.opponents[opponent].high,item.opponents[opponent].mean]).filter(Number.isFinite);
 const references=logarithmic?(data.depth1_call?.results||[]).filter(item=>['J','S'].includes(item.arm)&&item.exploitability_estimate>0):[];
 const positives=scores.filter(value=>value>0).concat(references.map(item=>item.exploitability_estimate));
 const ymin=logarithmic?Math.max(.0001,minimum(positives)*.7):Math.max(0,minimum(scores)-.015);
 const ymax=logarithmic?maximum(positives)*1.2:Math.min(1,maximum(scores)+.015);
 const transform=value=>logarithmic?Math.log10(Math.max(ymin,value)):value;
 const xtransform=value=>logarithmicX?Math.log10(value):value;
 const xp=value=>left+(xtransform(value)-xtransform(xmin))/(xtransform(xmax)-xtransform(xmin))*pw,yp=value=>top+(transform(ymax)-transform(Math.max(ymin,Math.min(ymax,value))))/(transform(ymax)-transform(ymin))*ph;
 ctx.lineWidth=1;ctx.strokeStyle='#edf0f4';ctx.fillStyle='#607083';ctx.textBaseline='middle';
 ctx.textAlign='center';
 for(const value of axisTicks(xmin,xmax,logarithmicX,Math.max(3,Math.floor(pw/90)))){
  const x=xp(value);ctx.beginPath();ctx.moveTo(x,top);ctx.lineTo(x,top+ph);ctx.stroke();
  ctx.fillText(tickLabel(value),x,top+ph+17);
 }
 ctx.textAlign='right';
 for(const value of axisTicks(ymin,ymax,logarithmic,5)){
  const y=yp(value);ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(left+pw,y);ctx.stroke();
  ctx.fillText(tickLabel(value),left-10,y);
 }
 ctx.strokeStyle='#c5ced8';ctx.beginPath();ctx.moveTo(left,top);ctx.lineTo(left,top+ph);ctx.lineTo(left+pw,top+ph);ctx.stroke();
 ctx.textAlign='center';
 ctx.fillText(axis==='roots'?'Roots in frozen calibration case (log)':axis==='edge_budget'?'Target own edges per update (log)':axis==='panel'?'Mean win probability against J/S':axis==='edges'?(logarithmicX?'Own-claim edges (billions, log scale)':'Cumulative own-claim edges (billions)'):axis==='iteration'?(logarithmicX?'CFR+ iteration (log scale)':'CFR+ iteration'):'Additional measured training min',left+pw/2,h-10);
 ctx.save();ctx.beginPath();ctx.rect(left,top,pw,ph);ctx.clip();
 for(const arm of data.arms){
  const color=data.colors[arm]||'#7960a8';
  const points=series.filter(item=>item.arm===arm).sort((a,b)=>xvalue(a)-xvalue(b));
  ctx.fillStyle=color;ctx.globalAlpha=.12;
  for(let index=1;index<points.length;index++){
   const earlier=points[index-1],later=points[index];
   const first=earlier.opponents[opponent],second=later.opponents[opponent];
   if(![first.low,first.high,second.low,second.high].every(Number.isFinite))continue;
   const x1=xp(xvalue(earlier)),x2=xp(xvalue(later));
   ctx.beginPath();ctx.moveTo(x1,yp(first.low));ctx.lineTo(x2,yp(second.low));
   ctx.lineTo(x2,yp(second.high));ctx.lineTo(x1,yp(first.high));ctx.closePath();ctx.fill();
  }
  ctx.globalAlpha=1;
  ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=2;ctx.beginPath();
  points.forEach((item,index)=>{const x=xp(xvalue(item)),y=yp(item.opponents[opponent].mean);
   if(index)ctx.lineTo(x,y);else ctx.moveTo(x,y);});ctx.setLineDash(data.dashes?.[arm]||[]);ctx.stroke();ctx.setLineDash([]);
  for(const [index,item] of points.entries()){if(index%(data.pointStride||1)&&index!==points.length-1)continue;const v=item.opponents[opponent],x=xp(xvalue(item)),y=yp(v.mean);
   if(Number.isFinite(v.low)&&Number.isFinite(v.high)){
    const low=yp(v.low),high=yp(v.high);
    ctx.lineWidth=1.5;ctx.beginPath();ctx.moveTo(x,low);ctx.lineTo(x,high);
    ctx.moveTo(x-5,low);ctx.lineTo(x+5,low);ctx.moveTo(x-5,high);ctx.lineTo(x+5,high);ctx.stroke();
   }
   ctx.beginPath();ctx.arc(x,y,4,0,2*Math.PI);ctx.fill();}
 }
 for(const reference of references){const y=yp(reference.exploitability_estimate);ctx.strokeStyle=reference.arm==='J'?'#666':'#8057a1';ctx.lineWidth=1;ctx.setLineDash([5,4]);ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(left+pw,y);ctx.stroke();ctx.setLineDash([]);}
 ctx.restore();ctx.textAlign='left';
 let legendX=left,legendY=15;
 const entries=data.arms.filter(arm=>series.some(item=>item.arm===arm)).map(arm=>({label:arm,color:data.colors[arm]||'#7960a8',dashed:Boolean(data.dashes?.[arm]?.length)}));
 entries.push(...references.map(item=>({label:item.arm+' reference',color:item.arm==='J'?'#666':'#8057a1',dashed:true})));
 for(const entry of entries){
  const width=ctx.measureText(entry.label).width+42;
  if(legendX+width>w-right){legendX=left;legendY+=18;}
  ctx.strokeStyle=entry.color;ctx.lineWidth=2;ctx.setLineDash(entry.dashed?[5,4]:[]);
  ctx.beginPath();ctx.moveTo(legendX,legendY);ctx.lineTo(legendX+16,legendY);ctx.stroke();ctx.setLineDash([]);
  ctx.fillStyle='#465468';ctx.fillText(entry.label,legendX+22,legendY);legendX+=width;
 }
}
function summary(estimate){return estimate?`${fmt(estimate.mean,4)} [${fmt(estimate.low,4)}, ${fmt(estimate.high,4)}] · ${estimate.reps} reps`:'—';}
let current=null;
function render(data){current=data;
 const rotation=data.edge_allocation||{};
 $('edgeRotation').innerHTML=`<b>Edge-matched expansion:</b> ${esc(rotation.status||'not started')} · active ${esc(rotation.active_arm||'none')} · block target ${rotation.block_target_min||0}m · final target 120m per arm · ${fmt((rotation.edge_target||10000000)/1e6,0)}M sampled own-claim edges per iteration`+
  (rotation.error?`<div class="bad">${esc(rotation.error)}</div>`:'');
 const selection=$('experimentFilter').value;
 const visible=arm=>selection==='all'||selection==='edge'&&arm.startsWith('E')||selection==='context'&&(arm.startsWith('E')||arm==='L1')||selection==='lr'&&!arm.startsWith('E');
 data={...data,arms:data.arms.filter(visible),matches:data.matches.filter(row=>visible(row.arm))};
 const call=data.depth1_call?.status||{},callRows=data.depth1_call?.results||[];
 $('callQueue').innerHTML=`<b>Depth-one CALL queue:</b> ${esc(call.status||'not started')} ${call.arm?esc(call.arm+'/'+call.snapshot):''} · ${call.games_per_seat||0} games/seat in active snapshot`+
  `<div class="muted">${callRows.length} policies with saved results. First pass: 2,000 games/seat; then refine to 10,000. Existing June pilot scores are reused. Search is recomputed for each target policy; returns integrate opponent-hand beliefs.</div>`+
  callRows.filter(row=>['J','S'].includes(row.arm)).map(row=>`<div class="muted">${esc(row.arm)} reference: ${fmt(row.exploitability_estimate,4)} [${fmt(row.low,4)}, ${fmt(row.high,4)}], ${row.games_per_seat} games/seat.</div>`).join('')+
  (call.error?`<div class="bad">${esc(call.error)}</div>`:'');
 const pilot=data.value_pilot||{},labels={fitted:'Frozen fitted responder',call:'Depth 1: CALL leaf',value:'Depth 1: learned value'};
 $('valuePilot').innerHTML=`<b>Depth-one continuation pilot:</b> ${esc(pilot.status||'not started')} · ${fmt((pilot.elapsed_s||0)/60,1)} phase min`+
  `<div class="muted">Fixed June 240m opponent. Higher discovered exploitability means a stronger responder. Current LR matches continue separately.</div>`+
  (pilot.error?`<div class="bad">${esc(pilot.error)}</div>`:'')+
  (pilot.validation?`<div class="muted">Value validation MSE by seat: ${pilot.validation.map(item=>fmt(item.mse,4)).join(', ')}</div>`:'')+
  (pilot.scores?`<table><thead><tr><th>Responder</th><th>Games/seat</th><th>First-seat win</th><th>Second-seat win</th><th>Discovered exploitability [95% CI]</th><th>Seconds/game</th></tr></thead><tbody>`+
   Object.entries(pilot.scores).filter(([arm,score])=>score).map(([arm,score])=>`<tr><td>${esc(labels[arm]||arm)}</td><td>${score.games_per_seat}</td><td>${fmt(score.p_first,4)}</td><td>${fmt(score.p_second,4)}</td><td>${fmt(score.exploitability_estimate,4)} [${fmt(score.low,4)}, ${fmt(score.high,4)}]</td><td>${fmt((pilot.timing_s?.[arm]||0)/(2*score.games_per_seat),3)}</td></tr>`).join('')+'</tbody></table>':'')+
  (pilot.value_minus_fitted?`<div class="muted">Learned-leaf minus fitted responder: ${fmt(pilot.value_minus_fitted.mean,4)} [${fmt(pilot.value_minus_fitted.low,4)}, ${fmt(pilot.value_minus_fitted.high,4)}]. Learned-leaf minus CALL leaf: ${fmt(pilot.value_minus_call.mean,4)} [${fmt(pilot.value_minus_call.low,4)}, ${fmt(pilot.value_minus_call.high,4)}].</div>`:'');
 const state=data.evaluator||{},age=state.age_s;
 const health=typeof age==='number'&&age<30;
 $('evaluator').innerHTML=`<b>Evaluator: <span class="${health?'good':'warn'}">${esc(state.status||'not started')}</span></b> · ${health?'heartbeat '+fmt(age,0)+'s ago':'check evaluator process'} · completed batches ${state.completed_batches||0} · running ${state.active?.length||0} · errors ${Object.keys(state.errors||{}).length}`+
  (state.active?.length?`<div class="muted">${state.active.map(job=>esc(`${job.arm}/${job.snapshot} vs ${job.opponent}, reps ${job.start}–${job.start+job.count-1}`)).join(' · ')}</div>`:'');
 const follow=data.continuation||{},chosen=follow.selected_arms||[];
 const scores=chosen.map(arm=>`${arm}: ${fmt(follow.selection_scores?.[arm]?.panel_mean??follow.scores?.[arm]?.panel_mean,4)}`).join(' · ');
 $('continuation').innerHTML=`<b>Post-screen continuation:</b> <span class="${follow.status==='complete'?'good':'warn'}">${esc(follow.status||'selection pending')}</span>`+
  ` · selected ${chosen.length?esc(chosen.join(', ')):'not yet selected'} · target ${follow.continuation_target_min||120} continuation min`+
  (follow.snapshot_cadence_minutes?` · O4 every ${fmt(follow.snapshot_cadence_minutes,0)} training min`:'')+
  (follow.active_arm?` · running ${esc(follow.active_arm)}`:'')+
  (scores?`<div class="muted">60m paired J/S panel scores: ${esc(scores)}</div>`:'')+
  (follow.completed_arms?.length?`<div class="muted">Completed: ${esc(follow.completed_arms.join(', '))}</div>`:'');
 $('trainers').innerHTML=data.arms.map(arm=>{
  const item=data.training[arm]||{},age=Date.now()-Date.parse(item.updated_utc||'1970-01-01');
  const active=age<120000&&item.status==='running';
  const own=(item.measured_training_s-(item.fork_start_training_s||0))/60;
  return `<div class="card"><b style="color:${data.colors[arm]||'#7960a8'}">${esc(arm)}</b> · <span class="${active?'good':'warn'}">${esc(item.status||'no status')}</span><br>`+
  `Training ${fmt(own,1)} min · iteration ${item.iteration??'—'}<br>`+
  `Own edges ${fmt((item.cumulative_sampled_claim_edges-(item.fork_start_sampled_claim_edges||0))/1e9,2)} billion · O4 ${fmt(item.o4_wall_s/60,1)} wall min`+
  (item.edge_controller?`<br>Next nominal K ${item.edge_controller.nominal_k} · last roots ${esc(item.edge_controller.last_roots.join('/'))}<br>Latest iteration ${fmt(item.edge_controller.last_iteration_edges/1e6,2)}M edges · last control window ${fmt(typeof item.edge_controller.last_mean_edges==='number'?item.edge_controller.last_mean_edges/1e6:null,2)}M<br><span class="${Math.abs(item.edge_controller.last_iteration_edges/(item.edge_controller.target_edges||10000000)-1)<=.15?'good':'warn'}">${fmt(100*item.edge_controller.last_iteration_edges/(item.edge_controller.target_edges||10000000),0)}% of ${fmt((item.edge_controller.target_edges||10000000)/1e6,0)}M edge target</span> · safety limits: ${esc(item.edge_controller.limits.join(', ')||'none')}`:'')+'</div>';
 }).join('');
 const rows=data.matches||[];
 $('results').innerHTML=rows.length?`<table><thead><tr><th>Arm</th><th>Snapshot</th><th>Iteration</th><th>J win rate [95% CI]</th><th>S win rate [95% CI]</th><th>Panel</th><th>Δ panel vs L3 (LR) / E42 (edge) [paired CI]</th><th>Depth 1 CALL [95% CI]</th><th>BR games/seat</th><th>H (held out)</th></tr></thead><tbody>`+
 rows.map(row=>`<tr><td>${esc(row.arm)}</td><td>${esc(row.snapshot)}</td><td>${row.iteration??'—'}</td><td>${summary(row.opponents.J)}</td><td>${summary(row.opponents.S)}</td><td>${summary(row.panel)}</td><td>${summary(row.delta_vs_L3)}</td><td>${row.depth1_call?`${fmt(row.depth1_call.exploitability_estimate,4)} [${fmt(row.depth1_call.low,4)}, ${fmt(row.depth1_call.high,4)}]`:'pending'}</td><td>${row.depth1_call?.games_per_seat??'—'}</td><td>${summary(row.opponents.H)}</td></tr>`).join('')+'</tbody></table>':'No ready policies yet.';
 graph('chartJ',data,'J');graph('chartS',data,'S');
 graph('chartEdgesJ',data,'J',false,'edges');graph('chartEdgesS',data,'S',false,'edges');
 graph('chartIterJ',data,'J',false,'iteration');graph('chartIterS',data,'S',false,'iteration');
 const brData={...data,matches:rows.map(row=>({...row,opponents:{BR:row.depth1_call?{mean:row.depth1_call.exploitability_estimate,low:row.depth1_call.low,high:row.depth1_call.high}:null}}))};
 graph('chartBR',brData,'BR',true);graph('chartBRPanel',brData,'BR',true,'panel');
 graph('chartBRIter',brData,'BR',true,'iteration',true);
 graph('chartBREdges',brData,'BR',true,'edges',true);
 $('updated').textContent=`Updated ${new Date().toLocaleTimeString()} · score intervals cover match randomness, not exploitability.`;
}
async function refresh(){try{const response=await fetch('/data.json',{cache:'no-store'});if(!response.ok)throw Error(response.status);render(await response.json());}
 catch(error){$('updated').textContent=`Refresh failed: ${error}`;}}
$('experimentFilter').addEventListener('change',()=>{if(current)render(current)});
addEventListener('resize',()=>{if(current)render(current)});refresh();setInterval(refresh,10000);
</script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18782)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path).path
            if route == "/data.json":
                body, kind = json.dumps(payload(root), allow_nan=False).encode(), "application/json"
            elif route == "/":
                body, kind = HTML.encode(), "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    print(f"LR screen dashboard: http://127.0.0.1:{args.port}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
