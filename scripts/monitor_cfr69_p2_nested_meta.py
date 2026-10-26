"""Read-only progress page for the three-claim P2 meta loop."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def solve_trace(path: Path) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    points = []
    for line in lines:
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if "iteration" in item and "elapsed_seconds_session" in item:
            points.append({"iteration": item["iteration"],
                           "seconds": item["elapsed_seconds_session"]})
    return points


def elapsed_since_birth(start: Path, finish: Path) -> float | None:
    if not start.exists() or not finish.exists():
        return None
    result = subprocess.run(["stat", "-c", "%W", str(start)],
                            capture_output=True, text=True, check=False)
    try:
        birth = int(result.stdout.strip())
    except ValueError:
        return None
    return max(0.0, finish.stat().st_mtime - birth) if birth > 0 else None


def state(root: Path, m10: Path) -> dict:
    rounds = []
    for meta in range(1, 1000):
        tag = f"q{meta:02d}"
        solve = root / f"solve_{tag}"
        column = root / f"leaf_table_p1_d1_q{meta-1:02d}"
        evaluation = root / f"evaluation_{tag}"
        if not (solve.exists() or evaluation.exists() or
                (meta > 1 and column.exists())):
            break
        metrics = read_json(evaluation / "metrics.json") or {}
        final_curve = (read_json(evaluation / "checkpoint_curve" /
                                 "snapshot_02000" / "metrics.json") or {}).get("FIRST_B")
        result = metrics.get("FIRST_B")
        if final_curve and (not result or final_curve.get("games", 0) >= result.get("games", 0)):
            result = final_curve
        solve_progress = read_json(solve / "progress.json")
        curve = []
        for iteration in range(200, 2001, 200):
            item = read_json(evaluation / "checkpoint_curve" /
                             f"snapshot_{iteration:05d}" / "metrics.json") or {}
            if item.get("FIRST_B"):
                curve.append({"iteration": iteration, **item["FIRST_B"]})
        rounds.append({"meta": meta,
                       "menu": ["B", "J", "Call"] + [f"D1(Q{i:02d})" for i in range(1, meta)],
                       "column": read_json(column / "progress.json") if meta > 1 else None,
                       "column_config": read_json(column / "config.json") if meta > 1 else None,
                       "solve": solve_progress,
                       "trace": solve_trace(solve / "run.log"),
                       "snapshots": sorted(int(p.parent.name.split("_")[-1]) for p in
                                           solve.glob("snapshot_*/complete.json")),
                       "solve_wall_seconds": elapsed_since_birth(solve / "run.log", solve / "run.log")
                       if solve_progress and solve_progress.get("status") == "complete" else None,
                       "round_wall_seconds": elapsed_since_birth(
                           solve / "run.log", evaluation / "fixed" / "metrics.json"),
                       "evaluation": read_json(evaluation / "progress.json"),
                       "result": result,
                       "optimized_d1": read_json(evaluation / "optimized_early_d1" /
                                                 "metrics.json"),
                       "curve": curve,
                       "curve_progress": read_json(evaluation / "checkpoint_curve" / "progress.json"),
                       "fixed": read_json(evaluation / "fixed" / "metrics.json")})
    historical_b = (read_json(m10.parent.parent /
                    "p2_p1d1_baselines_20261022" / "metrics.json") or {}).get("B")
    matched_b = (read_json(root / "evaluation_pure_b_highprecision" /
                 "metrics.json") or {}).get("FIRST_B")
    baseline_b = matched_b if matched_b and (not historical_b or
                 matched_b.get("games", 0) >= historical_b.get("games", 0)) else historical_b
    frozen_dir = root / "q01_frozen_d1_early_curve_20261024"
    frozen_curve = [item for iteration in range(200, 2001, 200)
                    if (item := read_json(frozen_dir /
                                          f"snapshot_{iteration:05d}" /
                                          "metrics.json")) is not None]
    # The Q01 524,288-game score predates the generic per-round evaluation.
    # Keep it visible until that same diagnostic is written in the new path.
    if rounds and not rounds[0]["optimized_d1"]:
        rounds[0]["optimized_d1"] = read_json(
            root / "q01_frozen_d1_early_curve_20261024" /
            "snapshot_02000" / "metrics.json")
    return {"m10_evaluation_complete": m10.exists(),
            "base_table": read_json(root / "leaf_table_p1_base_16" / "progress.json"),
            "pure_b_fresh_d1": baseline_b,
            "q01_frozen_d1_curve": frozen_curve,
            "q01_frozen_d1_progress": read_json(frozen_dir / "progress.json"),
            "rounds": rounds}


HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>P2 opening meta loop</title>
<style>
body{font:15px/1.45 system-ui;background:#10151e;color:#e7edf5;max-width:1120px;margin:auto;padding:24px}
h1{margin-bottom:4px}h2{font-size:21px;margin:0 0 10px}h3{font-size:16px;margin:16px 0 6px}p,small{color:#b7c6d5}
.card{background:#1b2431;border:1px solid #344355;border-radius:12px;padding:18px;margin:15px 0}.steps,.charts{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.charts{grid-template-columns:1fr 1fr;gap:18px}
.step{padding:12px;background:#15202c;border:1px solid #344355;border-radius:8px}.done{border-color:#538979}.live{border-color:#dfbd68}
.bar{height:9px;background:#34465a;border-radius:9px;overflow:hidden;margin:8px 0}.fill{height:100%;background:#71c8aa}
svg{width:100%;height:auto;background:#15202c;border-radius:8px}.note{font-size:13px;color:#9db0c1}
table{width:100%;border-collapse:collapse;margin-top:12px}th,td{padding:8px;text-align:left;border-bottom:1px solid #344355}th{color:#a9bac8;font-weight:600}
@media(max-width:770px){.steps,.charts{grid-template-columns:1fr}body{padding:12px}}
</style></head><body><h1>P2 opening meta loop</h1>
<p>Each Q round: value P1 continuations, run CFR+ on P2's first reply, then evaluate the exported P2 policy. P2 follows B after its first reply.</p>
<div id="status" class="card">Loading...</div><div id="optimized-d1" class="card"></div><div id="own-d1" class="card"></div><div id="q01-frozen-d1" class="card"></div><div id="rounds"></div>
<script>
const $=id=>document.getElementById(id),n=x=>Number(x||0).toLocaleString(),w=x=>(100*x).toFixed(2)+'%';
const dur=x=>x==null?'pending':Math.floor(x/60)+'m '+String(Math.round(x%60)).padStart(2,'0')+'s';
const bar=(x,y)=>'<div class="bar"><div class="fill" style="width:'+(y?Math.min(100,100*x/y):0)+'%"></div></div>';
function timeline(r){
 let p=r.trace||[];if(!p.length)return '<p>Waiting for iteration samples.</p>';
 let W=650,H=235,L=58,T=18,R=18,B=43,imax=r.solve?.total_iterations||p.at(-1).iteration,tmax=Math.max(1,p.at(-1).seconds);
 let x=v=>L+(W-L-R)*v/imax,y=v=>H-B-(H-T-B)*v/tmax;
 let d='M '+x(0)+','+y(0)+' '+p.map(q=>'L '+x(q.iteration)+','+y(q.seconds)).join(' ');
 let dots=(r.snapshots||[]).map(v=>{let q=p.find(q=>q.iteration===v)||p.at(-1);return '<circle cx="'+x(v)+'" cy="'+y(q.seconds)+'" r="3" fill="#ffd27c"/>'}).join('');
 let ticks=[0,.25,.5,.75,1].map(f=>'<text x="'+x(f*imax)+'" y="'+(H-17)+'" text-anchor="middle" fill="#a9bac8" font-size="12">'+Math.round(f*imax)+'</text>').join('');
 return '<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="CFR plus update versus time"><path d="M '+L+','+T+' V '+(H-B)+' H '+(W-R)+'" stroke="#64788a" fill="none"/><path d="'+d+'" stroke="#71c8aa" stroke-width="2.5" fill="none"/>'+dots+ticks+'<text x="'+W/2+'" y="'+(H-2)+'" text-anchor="middle" fill="#ccd8e2" font-size="12">CFR+ update</text><text x="8" y="'+T+'" fill="#ccd8e2" font-size="12">'+(tmax/60).toFixed(1)+' min</text></svg>';
}
const p2score=(v,ci)=>w(1-v)+' ['+w(1-ci[1])+', '+w(1-ci[0])+']';
function scoreTable(r,baseline){
 if(!r.result&&!r.fixed)return '<p>Whole-game evaluation pending.</p>';
 let rows='<tr><th>P1 opponent</th><th>P2=Q win [95% CI]</th><th>P2=B win [95% CI]</th></tr>';
 if(r.result){rows+='<tr><td>Own fresh P1 depth-one responder</td><td><b>'+p2score(r.result.p1_win,r.result.p1_win_ci95)+'</b></td><td>'+
   (baseline?p2score(baseline.p1_win,baseline.p1_win_ci95)+' ('+n(baseline.games)+' games)':'—')+'</td></tr>'}
 for(const name of ['B','J','M10'])if(r.fixed?.[name]){let f=r.fixed[name];rows+='<tr><td>Fixed P1='+name+'</td><td>'+p2score(f.Q.p1_win,f.Q.ci95)+'</td><td>'+p2score(f.B.p1_win,f.B.ci95)+'</td></tr>'}
 return '<table>'+rows+'</table><p class="note">Higher P2 win is better. Fixed opponents use matched deals; each fresh responder is trained against its own P2 policy, so that row is unpaired. Intervals cover game sampling, not responder-construction error.</p>';
}
function d1Plot(rounds,baseline){
 let points=rounds.filter(r=>r.result),W=780,H=280,L=75,R=735,T=20,B=225;
 if(!baseline)return '<h2>P2 win against own fresh depth-one responder</h2><p>Pure-B reference pending.</p>';
 let bv=1-baseline.p1_win,bc=[1-baseline.p1_win_ci95[1],1-baseline.p1_win_ci95[0]];
 let all=[bc[0],bc[1],...points.flatMap(r=>[1-r.result.p1_win_ci95[1],1-r.result.p1_win_ci95[0]])];
 let low=Math.floor((Math.min(...all)-.01)*100)/100,high=Math.ceil((Math.max(...all)+.01)*100)/100;
 if(high<=low)high=low+.02;
 let y=v=>B-(v-low)/(high-low)*(B-T),max=Math.max(2,...points.map(r=>r.meta)),x=v=>L+(v-.5)/(max-.5)*(R-L);
 let svg='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="P2 win against each policy own fresh depth-one responder by Q round">';
 for(let i=0;i<=4;i++){let v=low+(high-low)*i/4;svg+='<path d="M '+L+','+y(v)+' H '+R+'" stroke="#304254"/><text x="'+(L-8)+'" y="'+(y(v)+4)+'" text-anchor="end" fill="#a9bac8" font-size="12">'+w(v)+'</text>'}
 svg+='<rect x="'+L+'" y="'+y(bc[1])+'" width="'+(R-L)+'" height="'+(y(bc[0])-y(bc[1]))+'" fill="#e2bc6c" opacity=".13"/><path d="M '+L+','+y(bv)+' H '+R+'" stroke="#e2bc6c" stroke-dasharray="5 5"/><text x="'+(R-5)+'" y="'+(y(bv)-6)+'" text-anchor="end" fill="#e2bc6c" font-size="12">Pure B '+w(bv)+'</text>';
 if(points.length>1)svg+='<polyline points="'+points.map(r=>x(r.meta)+','+y(1-r.result.p1_win)).join(' ')+'" fill="none" stroke="#71c8aa" stroke-width="2.5"/>';
 for(const r of points){let v=1-r.result.p1_win,ci=[1-r.result.p1_win_ci95[1],1-r.result.p1_win_ci95[0]],xx=x(r.meta);svg+='<path d="M '+xx+','+y(ci[0])+' V '+y(ci[1])+'" stroke="#71c8aa" stroke-width="2"/><circle cx="'+xx+'" cy="'+y(v)+'" r="5" fill="#71c8aa"><title>Q'+String(r.meta).padStart(2,'0')+': '+p2score(r.result.p1_win,r.result.p1_win_ci95)+'</title></circle><text x="'+xx+'" y="'+(B+20)+'" text-anchor="middle" fill="#ccd8e2" font-size="12">Q'+String(r.meta).padStart(2,'0')+'</text>'}
 return '<h2>P2 win vs its own fresh depth-one P1 responder</h2>'+svg+'</svg><p class="note">Higher is better for P2. Pure B: <b>'+p2score(baseline.p1_win,baseline.p1_win_ci95)+'</b> from '+n(baseline.games)+' games. Q points use the largest completed final-snapshot evaluation for each round; sample counts appear below. The attacks differ by policy.</p>';
}
function optimizedD1Plot(rounds){
 let points=rounds.filter(r=>r.optimized_d1?.p2_win!=null);
 let out='<h2>Main diagnostic: P2 win vs optimized start + D1(Qᵢ)</h2>';
 if(!points.length)return out+'<p>Waiting for the first completed D1 continuation column.</p>';
 let W=780,H=285,L=72,R=735,T=20,B=228;
 let all=points.flatMap(r=>r.optimized_d1.p2_win_ci95);
 let lo=Math.floor((Math.min(...all)-.005)*200)/200,hi=Math.ceil((Math.max(...all)+.005)*200)/200;
 if(hi<=lo)hi=lo+.01;
 let max=Math.max(2,...rounds.map(r=>r.meta)),x=i=>L+(i-1)/(max-1)*(R-L),y=v=>B-(v-lo)/(hi-lo)*(B-T);
 out+='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="P2 win against optimized P1 early play and each policy own frozen depth-one continuation by Q round">';
 for(let j=0;j<=4;j++){let v=lo+(hi-lo)*j/4;out+='<path d="M '+L+','+y(v)+' H '+R+'" stroke="#304254"/><text x="'+(L-8)+'" y="'+(y(v)+4)+'" text-anchor="end" fill="#a9bac8" font-size="12">'+w(v)+'</text>'}
 if(points.length>1)out+='<polyline points="'+points.map(r=>x(r.meta)+','+y(r.optimized_d1.p2_win)).join(' ')+'" fill="none" stroke="#f4a77b" stroke-width="2.8"/>';
 for(const r of points){let p=r.optimized_d1,xx=x(r.meta);out+='<path d="M '+xx+','+y(p.p2_win_ci95[0])+' V '+y(p.p2_win_ci95[1])+'" stroke="#f4a77b" stroke-width="2"/><circle cx="'+xx+'" cy="'+y(p.p2_win)+'" r="5" fill="#f4a77b"/><text x="'+xx+'" y="'+(B+20)+'" text-anchor="middle" fill="#ccd8e2" font-size="12">Q'+String(r.meta).padStart(2,'0')+'</text>'}
 out+='</svg><p class="note">P1 opening and first response are optimized against Qᵢ with saved D1(Qᵢ) continuation values; complete games then use that frozen D1 at later P1 decisions. Each point appears after the next round builds its D1 column. Higher is better for P2. Intervals cover replay sampling, not continuation-value error or attacker strength.</p>';
 out+='<table><tr><th>P2 policy</th><th>P2 win [95% CI]</th><th>Games</th></tr>'+points.map(r=>{let p=r.optimized_d1;return '<tr><td>Q'+String(r.meta).padStart(2,'0')+'</td><td><b>'+w(p.p2_win)+' ['+w(p.p2_win_ci95[0])+', '+w(p.p2_win_ci95[1])+']</b></td><td>'+n(p.games)+'</td></tr>'}).join('')+'</table>';
 return out;
}
function checkpointPlot(r,baseline){
 let pts=r.curve||[];
 if(!pts.length)return '<p>Fresh depth-one snapshot scores pending.</p>';
 let W=780,H=275,L=72,R=735,T=18,B=220;
 let bounds=pts.flatMap(p=>[1-p.p1_win_ci95[1],1-p.p1_win_ci95[0]]);
 if(baseline)bounds.push(1-baseline.p1_win_ci95[1],1-baseline.p1_win_ci95[0]);
 let lo=Math.floor((Math.min(...bounds)-.005)*200)/200,hi=Math.ceil((Math.max(...bounds)+.005)*200)/200;
 if(hi<=lo)hi=lo+.01;
 let x=i=>L+(i-200)/1800*(R-L),y=v=>B-(v-lo)/(hi-lo)*(B-T);
 let out='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="P2 win against own fresh depth-one P1 responder by CFR plus update">';
 for(let j=0;j<=4;j++){let v=lo+(hi-lo)*j/4;out+='<path d="M '+L+','+y(v)+' H '+R+'" stroke="#304254"/><text x="'+(L-8)+'" y="'+(y(v)+4)+'" text-anchor="end" fill="#a9bac8" font-size="12">'+w(v)+'</text>'}
 if(baseline){let v=1-baseline.p1_win;out+='<path d="M '+L+','+y(v)+' H '+R+'" stroke="#e2bc6c" stroke-dasharray="5 5"/>'}
 if(pts.length>1)out+='<polyline points="'+pts.map(p=>x(p.iteration)+','+y(1-p.p1_win)).join(' ')+'" fill="none" stroke="#71c8aa" stroke-width="2.5"/>';
 for(const p of pts){let ci=[1-p.p1_win_ci95[1],1-p.p1_win_ci95[0]],xx=x(p.iteration),v=1-p.p1_win;out+='<path d="M '+xx+','+y(ci[0])+' V '+y(ci[1])+'" stroke="#71c8aa" stroke-width="2"/><circle cx="'+xx+'" cy="'+y(v)+'" r="4" fill="#71c8aa"/>'}
 for(const i of [200,600,1000,1400,1800,2000])out+='<text x="'+x(i)+'" y="'+(B+20)+'" text-anchor="middle" fill="#ccd8e2" font-size="12">'+i+'</text>';
 out+='</svg><p class="note">Each point has a fresh P1 depth-one responder. Bars are 95% game-sampling intervals; yellow line is the pure-B score.</p>';
 out+='<table><tr><th>CFR+ update</th><th>P2 win [95% CI]</th><th>Games</th></tr>'+pts.map(p=>'<tr><td>'+n(p.iteration)+'</td><td>'+p2score(p.p1_win,p.p1_win_ci95)+'</td><td>'+n(p.games)+'</td></tr>').join('')+'</table>';
 return out;
}
function frozenQ01Plot(points,progress){
 let title='<h2>Q01 checkpoints vs fixed D1(Q01 final)</h2>';
 if(!points.length)return title+'<p>Whole-game checkpoint replays pending.</p>';
 let W=780,H=275,L=72,R=735,T=18,B=220;
 let bounds=points.flatMap(p=>p.p2_win_ci95);
 let lo=Math.floor((Math.min(...bounds)-.005)*200)/200,hi=Math.ceil((Math.max(...bounds)+.005)*200)/200;
 if(hi<=lo)hi=lo+.01;
 let x=i=>L+(i-200)/1800*(R-L),y=v=>B-(v-lo)/(hi-lo)*(B-T);
 let out='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="P2 win against optimized P1 early play and fixed final Q01 depth-one continuation by CFR plus update">';
 for(let j=0;j<=4;j++){let v=lo+(hi-lo)*j/4;out+='<path d="M '+L+','+y(v)+' H '+R+'" stroke="#304254"/><text x="'+(L-8)+'" y="'+(y(v)+4)+'" text-anchor="end" fill="#a9bac8" font-size="12">'+w(v)+'</text>'}
 if(points.length>1)out+='<polyline points="'+points.map(p=>x(p.iteration)+','+y(p.p2_win)).join(' ')+'" fill="none" stroke="#f4a77b" stroke-width="2.5"/>';
 for(const p of points){let xx=x(p.iteration),ci=p.p2_win_ci95;out+='<path d="M '+xx+','+y(ci[0])+' V '+y(ci[1])+'" stroke="#f4a77b" stroke-width="2"/><circle cx="'+xx+'" cy="'+y(p.p2_win)+'" r="4" fill="#f4a77b"/>'}
 for(const i of [200,600,1000,1400,1800,2000])out+='<text x="'+x(i)+'" y="'+(B+20)+'" text-anchor="middle" fill="#ccd8e2" font-size="12">'+i+'</text>';
 out+='</svg><p class="note">P1 opening and first response are optimized separately against each Q01 checkpoint, then the same saved D1(Q01 at update 2000) plays later decisions. This is a fixed cross-attack diagnostic, not fresh exploitability for each checkpoint. Bars cover game sampling only.</p>';
 if(progress&&progress.status==='running')out+='<p>Replay in progress: update '+n(progress.iteration||progress.current_iteration)+'; '+n(progress.evaluated_games)+' games.</p>';
 out+='<table><tr><th>CFR+ update</th><th>P2 win [95% CI]</th><th>Saved-leaf estimate</th><th>Games</th></tr>'+points.map(p=>'<tr><td>'+n(p.iteration)+'</td><td><b>'+w(p.p2_win)+' ['+w(p.p2_win_ci95[0])+', '+w(p.p2_win_ci95[1])+']</b></td><td>'+w(p.saved_leaf_p2_win)+'</td><td>'+n(p.games)+'</td></tr>').join('')+'</table>';
 return title+out;
}
function step(cls,title,content){return '<div class="step '+cls+'"><strong>'+title+'</strong><div>'+content+'</div></div>'}
function card(r,baseline){
 let tag='Q'+String(r.meta).padStart(2,'0'),c=r.column,s=r.solve,cDone=r.meta===1||c?.status==='complete',sDone=s?.status==='complete',eDone=!!r.result&&!!r.fixed;
 let cText=r.meta===1?'Starting P1 menu: B, J, always Call. No new responder.':c?n(c.completed_histories)+' / '+n(c.total_histories)+' public histories checkpointed'+bar(c.completed_histories,c.total_histories)+'<small>'+n(r.column_config?.workers)+' workers, checkpoint every '+n(r.column_config?.checkpoint_every)+' histories per worker.</small>':'Waiting for new P1 responder values.';
 let sText=s?n(s.iteration)+' / '+n(s.total_iterations)+' CFR+ updates'+bar(s.iteration,s.total_iterations)+n(s.completed_roots)+' sampled roots; '+dur(s.elapsed_seconds_session)+' update compute':'Waiting for continuation values.';
 let eText=r.result?'P2 win versus own fresh P1 depth-one responder: <b>'+p2score(r.result.p1_win,r.result.p1_win_ci95)+'</b>':r.evaluation?'Evaluating whole games.':'Waiting for final policy.';
 let html='<section class="card"><h2>'+tag+' <small>P1 options: '+r.menu.join(', ')+'</small></h2><div class="steps">'+step(cDone?'done':'live','1. Build continuation values',cText)+step(sDone?'done':cDone?'live':'','2. Run CFR+',sText)+step(eDone?'done':sDone?'live':'','3. Evaluate whole games',eText)+'</div>';
 if(s){html+='<p><b>'+n(r.snapshots.length)+'</b> saved snapshots; solver wall time <b>'+dur(r.solve_wall_seconds)+'</b> (including loading/export)';if(r.round_wall_seconds!=null)html+='; <b>'+dur(r.round_wall_seconds)+'</b> from solve start through evaluations';html+='.</p><h3>Whole-game results, P2 view</h3>'+scoreTable(r,baseline)+'<h3>Fresh responder by CFR+ update</h3>'+checkpointPlot(r,baseline)+'<h3>CFR+ update time</h3>'+timeline(r)}
 return html+'</section>';
}
async function tick(){try{let s=await(await fetch('/state',{cache:'no-store'})).json(),base=s.base_table,active=s.rounds.find(r=>!(r.result&&r.fixed))||s.rounds.at(-1),rescoring=s.rounds.find(r=>r.curve_progress?.status==='running'&&r.curve_progress?.games>=65536),scoring=s.rounds.find(r=>r.meta>1&&r.column?.status==='complete'&&!s.rounds.find(q=>q.meta===r.meta-1)?.optimized_d1),label=rescoring?'Rescoring Q'+String(rescoring.meta).padStart(2,'0')+' at CFR+ update '+n(rescoring.curve_progress.current_cfr_iteration):scoring?'Scoring optimized start + D1(Q'+String(scoring.meta-1).padStart(2,'0')+')':!s.m10_evaluation_complete?'Waiting for M10':base?.status!=='complete'?'Building starting table':!active?'Starting Q01':active.meta>1&&active.column?.status==='paused'?'Q'+String(active.meta).padStart(2,'0')+' continuation work paused':active.meta>1&&active.column?.status!=='complete'?'Building responder values for Q'+String(active.meta).padStart(2,'0'):active.solve?.status!=='complete'?'Running Q'+String(active.meta).padStart(2,'0')+' CFR+':!active.result||!active.fixed?'Evaluating Q'+String(active.meta).padStart(2,'0'):'Round complete';
 $('status').innerHTML='<h2>Now: '+label+'</h2><p>M10 gate: '+(s.m10_evaluation_complete?'complete':'waiting')+'. Starting B/J/Call table: '+(base?n(base.completed_histories)+' / '+n(base.total_histories):'waiting')+'.</p>';
 $('optimized-d1').innerHTML=optimizedD1Plot(s.rounds);
 $('own-d1').innerHTML=d1Plot(s.rounds,s.pure_b_fresh_d1);
 $('q01-frozen-d1').innerHTML=frozenQ01Plot(s.q01_frozen_d1_curve||[],s.q01_frozen_d1_progress);
 $('rounds').innerHTML=s.rounds.map(r=>card(r,s.pure_b_fresh_d1)).join('')||'<div class="card">No Q round has started.</div>';
 }catch(e){$('status').textContent='Dashboard read failed: '+e}setTimeout(tick,5000)}tick();
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--m10-evaluation", type=Path, required=True)
    ap.add_argument("--port", type=int, default=18790)
    args = ap.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/state":
                data = json.dumps(state(args.root, args.m10_evaluation)).encode()
                typ = "application/json"
            elif self.path == "/":
                data = HTML.encode()
                typ = "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", typ)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
