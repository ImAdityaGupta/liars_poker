#!/usr/bin/env python3
"""Read-only dashboard for a running 69-claim sparse-Q trainer."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import time
from urllib.parse import urlsplit


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    try:
        with path.open(encoding="utf-8") as source:
            for line in source:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    return rows


def read_training(path: Path) -> tuple[list[dict], dict]:
    sampled = []
    latest = {}
    try:
        stride = max(1, path.stat().st_size // (600 * 1500))
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source):
                if line_number % stride:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                sampled.append(row)
        with path.open("rb") as source:
            source.seek(max(0, path.stat().st_size - 8192))
            lines = source.read().splitlines()
            for line in reversed(lines):
                try:
                    latest = json.loads(line)
                    break
                except ValueError:
                    continue
    except OSError:
        pass
    if latest and (not sampled or sampled[-1].get("iteration") != latest.get("iteration")):
        sampled.append(latest)
    return sampled, latest


def gpu_status() -> dict:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=3,
        )
        used, total, utilization = [int(part.strip()) for part in result.stdout.splitlines()[0].split(",")]
        return {"used_mib": used, "total_mib": total, "utilization_percent": utilization}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return {}


def payload(run: Path) -> dict:
    sampled, latest = read_training(run / "training.jsonl")
    curves = [
        {
            "measured_training_min": row.get("measured_training_min"),
            "roots_by_player": row.get("roots_by_player"),
            "regret_learning_rates": row.get("regret_learning_rates"),
            "action_sampling": {
                "claim_edge_fraction": row.get("action_sampling", {}).get("claim_edge_fraction"),
            },
        }
        for row in sampled
    ]
    q_fits = read_jsonl(run / "q_fit.jsonl")
    snapshots = read_jsonl(run / "snapshots.jsonl")
    snapshot_status = [
        {"label": row["snapshot"], "iteration": row["iteration"],
         "ready": (run / "snapshots" / row["snapshot"] / "READY.json").exists(),
         "measured_training_min": row["measured_training_min"]}
        for row in snapshots
    ]
    recorded_labels = {row["label"] for row in snapshot_status}
    fitting_snapshot = None
    for directory in sorted((run / "snapshots").glob("*m")):
        if directory.name not in recorded_labels and not (directory / "READY.json").exists():
            if (directory / "FIT_INPUT.pt").exists():
                fitting_snapshot = directory.name
                snapshot_status.append({
                    "label": directory.name, "iteration": latest.get("iteration"),
                    "ready": False, "fitting": True,
                    "measured_training_min": latest.get("measured_training_min"),
                })
    checkpoint = run / "latest_checkpoint.pt"
    training_log = run / "training.jsonl"
    now = time.time()
    disk = shutil.disk_usage(run)
    return {
        "run_dir": str(run),
        "summary": read_json(run / "summary.json", {}),
        "latest": latest,
        "training": curves,
        "q_fits": q_fits,
        "snapshots": snapshots,
        "snapshot_status": snapshot_status,
        "fitting_snapshot": fitting_snapshot,
        "checkpoint_gib": checkpoint.stat().st_size / 1024**3 if checkpoint.exists() else None,
        "checkpoint_age_min": (now - checkpoint.stat().st_mtime) / 60 if checkpoint.exists() else None,
        "training_age_s": now - training_log.stat().st_mtime if training_log.exists() else None,
        "disk_free_gib": disk.free / 1024**3,
        "gpu": gpu_status(),
    }


HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>69-claim training</title>
<style>
:root{font-family:system-ui,sans-serif;color:#172333;background:#f4f7fb}
body{max-width:1450px;margin:22px auto;padding:0 18px}h1{margin-bottom:4px}
.muted{color:#58697c;font-size:13px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.card{background:white;border:1px solid #dce4ec;border-radius:12px;padding:16px;margin:12px 0;box-shadow:0 1px 3px #1d30450d}
.metrics{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:12px}.metric b{display:block;font-size:20px}
.metric span{color:#58697c;font-size:12px}canvas{width:100%;height:245px;display:block}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:8px;text-align:left;border-bottom:1px solid #e6ebf1}
.good{color:#087454}.warn{color:#a3550c}.bad{color:#b52727}
@media(max-width:850px){.grid{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(3,1fr)}}
</style></head><body>
<h1>69 claims · sparse Q + adaptive CFR+</h1>
<div class="muted">Full / 4 / 2 own expansion · neural policies every 30 measured minutes · resumable checkpoint hourly · no BR evaluation</div>
<div class="card metrics" id="metrics">Loading…</div>
<div class="grid">
 <div class="card"><h3>Roots per iteration</h3><canvas id="roots"></canvas></div>
 <div class="card"><h3>Regret learning rate</h3><canvas id="rates"></canvas></div>
 <div class="card"><h3>Q held-out MSE</h3><canvas id="qfit"></canvas></div>
 <div class="card"><h3>Expanded claim fraction</h3><canvas id="edges"></canvas></div>
</div>
<div class="card"><h3>Latest iteration</h3><div id="latest">Waiting for training data.</div></div>
<div class="card"><h3>Policy snapshots</h3><div id="snapshots">None yet.</div></div>
<div class="muted" id="updated"></div>
<script>
const $=id=>document.getElementById(id);
const fmt=(value,digits=2)=>typeof value==='number'&&Number.isFinite(value)?value.toFixed(digits):'—';
const esc=value=>String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
function draw(id,series,logY=false){
 const canvas=$(id),scale=window.devicePixelRatio||1,width=canvas.clientWidth,height=canvas.clientHeight;
 canvas.width=Math.round(width*scale);canvas.height=Math.round(height*scale);
 const context=canvas.getContext('2d');context.scale(scale,scale);context.clearRect(0,0,width,height);
 const left=57,right=18,top=15,bottom=42,plotWidth=width-left-right,plotHeight=height-top-bottom;
 const points=series.flatMap(item=>item.points.filter(point=>Number.isFinite(point[0])&&Number.isFinite(point[1])&&(!logY||point[1]>0)));
 context.font='12px system-ui';context.fillStyle='#58697c';
 if(!points.length){context.fillText('Waiting for data',left+10,top+35);return;}
 let xmin=Math.min(...points.map(point=>point[0])),xmax=Math.max(...points.map(point=>point[0]));
 let ymin=Math.min(...points.map(point=>logY?Math.log10(point[1]):point[1]));
 let ymax=Math.max(...points.map(point=>logY?Math.log10(point[1]):point[1]));
 if(xmin===xmax){xmin=Math.max(0,xmin-1);xmax+=1;}if(ymin===ymax){ymin-=.1;ymax+=.1;}
 const xp=value=>left+(value-xmin)/(xmax-xmin)*plotWidth;
 const yp=value=>top+(ymax-(logY?Math.log10(value):value))/(ymax-ymin)*plotHeight;
 context.strokeStyle='#e3e9ef';context.lineWidth=1;
 for(let tick=0;tick<=4;tick++){
  const x=left+plotWidth*tick/4,y=top+plotHeight*tick/4;
  context.beginPath();context.moveTo(x,top);context.lineTo(x,top+plotHeight);context.moveTo(left,y);context.lineTo(left+plotWidth,y);context.stroke();
  context.fillStyle='#58697c';context.fillText(fmt(xmin+(xmax-xmin)*tick/4,0),x-9,top+plotHeight+17);
  const label=logY?Math.pow(10,ymax-(ymax-ymin)*tick/4):ymax-(ymax-ymin)*tick/4;
  context.fillText(logY?label.toExponential(0):fmt(label,2),3,y+4);
 }
 context.fillText('Measured training minutes',left+plotWidth/2-65,height-3);
 for(const item of series){
  const valid=item.points.filter(point=>Number.isFinite(point[0])&&Number.isFinite(point[1])&&(!logY||point[1]>0));
  if(!valid.length)continue;
  context.strokeStyle=item.color;context.lineWidth=2;context.beginPath();
  valid.forEach((point,index)=>index?context.lineTo(xp(point[0]),yp(point[1])):context.moveTo(xp(point[0]),yp(point[1])));
  context.stroke();
 }
 let legendX=left+5;
 for(const item of series){context.fillStyle=item.color;context.fillRect(legendX,top+4,11,3);legendX+=16;context.fillText(item.name,legendX,top+10);legendX+=context.measureText(item.name).width+17;}
}
let latestData=null;
function render(data){
 latestData=data;const row=data.latest||{},summary=data.summary||{},gpu=data.gpu||{};
 const age=data.training_age_s,active=typeof age==='number'&&age<120;
 const state=summary.status==='paused'?'Paused':summary.status==='target_reached'?'Finished':data.fitting_snapshot?`Fitting O4 ${data.fitting_snapshot}`:active?'Training':'Stale / check tmux';
 const stateClass=active?'good':'warn';
 const cells=[['Status',`<span class="${stateClass}">${state}</span>`],['Training min',fmt(row.measured_training_min??summary.measured_training_s/60,1)],
  ['Iteration',row.iteration??summary.iteration??0],['Q ready',row.q_ready?'Yes':'No'],
  ['GPU',gpu.utilization_percent===undefined?'—':`${gpu.utilization_percent}% · ${fmt(gpu.used_mib/1024,1)} GiB`],
  ['Disk free',`${fmt(data.disk_free_gib,1)} GiB`]];
 $('metrics').innerHTML=cells.map(([name,value])=>`<div class="metric"><span>${name}</span><b>${value}</b></div>`).join('');
 const sampling=row.action_sampling||{};
 $('latest').innerHTML=`<table><tr><th>Roots P1 / P2</th><th>Iteration s</th><th>Regret rows P1 / P2</th><th>ESS fraction</th><th>Max importance weight</th><th>Checkpoint</th></tr>`+
 `<tr><td>${(row.roots_by_player||[]).join(' / ')||'—'}</td><td>${fmt(row.iteration_s,2)}</td><td>${(row.regret_records||[]).join(' / ')||'—'}</td>`+
 `<td>${fmt(sampling.regret_weight_ess_fraction,5)}</td><td>${fmt(sampling.max_regret_weight,0)}</td><td>${fmt(data.checkpoint_gib,2)} GiB · ${fmt(data.checkpoint_age_min,0)} min old</td></tr></table>`;
 const snapshots=data.snapshot_status||[];
 $('snapshots').innerHTML=snapshots.length?`<table><tr><th>Training point</th><th>Iteration</th><th>O4 status</th></tr>${snapshots.map(item=>`<tr><td>${esc(item.label)}</td><td>${item.iteration}</td><td>${item.ready?'Ready':item.fitting?'Fitting':'Pending'}</td></tr>`).join('')}</table>`:'First snapshot due at 30 measured training minutes.';
 const rows=data.training||[],q=data.q_fits||[];
 draw('roots',[{name:'P1',color:'#2563a6',points:rows.map(item=>[item.measured_training_min,item.roots_by_player?.[0]])},
               {name:'P2',color:'#db7129',points:rows.map(item=>[item.measured_training_min,item.roots_by_player?.[1]])}]);
 draw('rates',[{name:'P1',color:'#2563a6',points:rows.map(item=>[item.measured_training_min,item.regret_learning_rates?.[0]])},
               {name:'P2',color:'#db7129',points:rows.map(item=>[item.measured_training_min,item.regret_learning_rates?.[1]])}],true);
 draw('qfit',[{name:'Q',color:'#117c69',points:q.map(item=>[item.measured_training_min,item.validation_mse])},
              {name:'Zero baseline',color:'#9b6a9b',points:q.map(item=>[item.measured_training_min,item.zero_validation_mse])}]);
 draw('edges',[{name:'Sampled / available',color:'#7b58a5',points:rows.map(item=>[item.measured_training_min,item.action_sampling?.claim_edge_fraction])}]);
 $('updated').textContent=`Updated ${new Date().toLocaleTimeString()} · run ${data.run_dir}`;
}
async function refresh(){try{const response=await fetch('/data.json',{cache:'no-store'});if(!response.ok)throw Error(response.status);render(await response.json());}
 catch(error){$('updated').textContent=`Refresh failed: ${error}`;}}
window.addEventListener('resize',()=>{if(latestData)render(latestData);});refresh();setInterval(refresh,15000);
</script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18781)
    args = parser.parse_args()
    run = args.run_dir.resolve(strict=True)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path).path
            if route not in {"/", "/data.json"}:
                self.send_error(404)
                return
            if route == "/data.json":
                body = json.dumps(payload(run), allow_nan=False).encode()
                kind = "application/json"
            else:
                body = HTML.encode()
                kind = "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    print(f"69-claim dashboard: http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
