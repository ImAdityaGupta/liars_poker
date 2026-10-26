"""Read-only fixed-menu V comparison dashboard."""
import argparse,json,sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_cfr69_v_openings import summarize, BLOCKS

def read(p,default=None):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return default

def state(root):
    results=read(root/'results.json',{})
    return dict(status=read(root/'status.json',{}),manifest=read(root/'manifest.json',{}),
        calibration=read(root/'calibration/progress.json',{}),checks=read(root/'checks.json',{}),
        results=results,opening_behavior=summarize(results),
        solves={p.name:read(p/'progress.json',{}) for p in root.glob('V_lambda*') if p.is_dir()},
        evaluations={p.name:read(p/'progress.json',{}) for p in (root/'evaluations').glob('*') if p.is_dir()})

HTML='''<!doctype html><meta charset="utf-8"><title>V continuation adjustment</title>
<style>body{background:#101925;color:#e4edf5;font:15px system-ui;max-width:1250px;margin:32px auto;padding:0 20px}section{background:#192636;padding:20px;border-radius:12px;margin:18px 0}h1{color:#77ddc7}td,th{text-align:left;padding:10px;border-bottom:1px solid #35465b}table{width:100%;border-collapse:collapse}p{color:#aebfd2}canvas{width:100%;height:300px}pre{white-space:pre-wrap}</style>
<h1>V: Brown continuation adjustment</h1><p>B reference and suffix; retained M10 menu. Three fresh 2,000-update solves, 65,536 roots/player/update. Evaluation uses real, unadjusted payoffs.</p>
<section><h2 id="status">Connecting</h2><pre id="progress"></pre><p id="error"></p></section>
<section><h2>P1 wins against its own fresh D1</h2><p>Higher is better. Error bars are 95% game-sampling CIs, not uncertainty about exact exploitability or training noise.</p><canvas id="plot"></canvas></section>
<section><h2>Whole-game evaluation</h2><p>65,536 paired deals per matchup. Differences compare the corresponding fresh attacker for each policy.</p><table id="results"></table></section>
<section><h2>How do we open?</h2><p>Exact opening frequencies, weighted by the actual starting-hand distribution. These are played claim families, not the cards held. No additional games or sampling confidence intervals.</p><canvas id="families" style="height:340px"></canvas><table id="familyTable"></table><h3>Change from lambda 0</h3><p>Percentage-point differences. Positive means this family is opened more often.</p><table id="familyDelta"></table></section>
<section><h2>CFR+ progress</h2><table id="solves"></table></section><p id="updated"></p>
<script>
const $=x=>document.getElementById(x),pct=x=>(100*x).toFixed(3)+'%',fmt=m=>m?pct(m.win)+' ['+m.ci95.map(pct).join(', ')+']':'Pending';
function plot(results){let c=$('plot'),d=devicePixelRatio,w=c.clientWidth,h=300;c.width=w*d;c.height=h*d;let ctx=c.getContext('2d');ctx.scale(d,d);let ps=Object.entries(results).filter(([k,v])=>v.metrics.fresh_D1);if(!ps.length)return;let lo=Math.floor(Math.min(...ps.map(([k,v])=>v.metrics.fresh_D1.ci95[0]))*100)/100-.005,hi=Math.ceil(Math.max(...ps.map(([k,v])=>v.metrics.fresh_D1.ci95[1]))*100)/100+.005,Y=v=>250-(v-lo)/(hi-lo)*220;ctx.font='12px system-ui';for(let i=0;i<5;i++){let v=lo+(hi-lo)*i/4;ctx.fillStyle='#b4c5d6';ctx.fillText(pct(v),4,Y(v)+4);ctx.strokeStyle='#35465b';ctx.beginPath();ctx.moveTo(70,Y(v));ctx.lineTo(w-10,Y(v));ctx.stroke()}ps.forEach(([k,v],i)=>{let x=95+(i+.5)/ps.length*(w-120),m=v.metrics.fresh_D1;ctx.fillStyle=ctx.strokeStyle=k.startsWith('V_')?'#77ddc7':'#aabdf0';ctx.beginPath();ctx.moveTo(x,Y(m.ci95[0]));ctx.lineTo(x,Y(m.ci95[1]));ctx.stroke();ctx.beginPath();ctx.arc(x,Y(m.win),5,0,7);ctx.fill();ctx.textAlign='center';ctx.fillText(k,x,280);ctx.textAlign='left'})}
async function tick(){try{let d=await(await fetch('/data')).json();$('status').textContent=(d.status.status||'Preparing')+' / '+(d.status.stage||'');$('error').textContent=d.status.error||'';let progress=d.status.stage==='checks'?d.calibration:d.status.stage?.startsWith('eval')?d.evaluations:d.solves;$('progress').textContent=JSON.stringify(progress,null,2);$('results').innerHTML='<tr><th>Policy</th><th>Own fresh D1 [95% CI]</th><th>B [95% CI]</th><th>J [95% CI]</th><th>Paired D1 change vs lambda=0 [95% CI]</th></tr>'+Object.entries(d.results).map(([k,v])=>'<tr><td>'+k+'</td><td>'+fmt(v.metrics.fresh_D1)+'</td><td>'+fmt(v.metrics.B)+'</td><td>'+fmt(v.metrics.J)+'</td><td>'+fmt(v.metrics.fresh_D1.paired_vs?.V_lambda0)+'</td></tr>').join('');$('solves').innerHTML='<tr><th>Arm</th><th>Status</th><th>Updates / 2,000</th><th>Elapsed minutes</th></tr>'+Object.entries(d.solves).map(([k,v])=>'<tr><td>'+k+'</td><td>'+(v.status||'loading')+'</td><td>'+(v.batches||0)+'</td><td>'+((v.elapsed_seconds||0)/60).toFixed(1)+'</td></tr>').join('');plot(d.results);$('updated').textContent='Refreshed '+new Date().toLocaleTimeString()}catch(e){$('error').textContent=String(e)}}tick();setInterval(tick,10000);
const familyBlocks=__FAMILY_BLOCKS__;
function openings(results){
 let rows=Object.entries(results).filter(([k,v])=>v.behavior?.opening_claim_mass).map(([name,v])=>({name,values:familyBlocks.map(b=>b.indices.reduce((sum,i)=>sum+v.behavior.opening_claim_mass[i],0))}));
 const header='<tr><th>Policy</th>'+familyBlocks.map(b=>'<th>'+b.label+'</th>').join('')+'</tr>';
 $('familyTable').innerHTML=header+rows.map(r=>'<tr><td>'+r.name+'</td>'+r.values.map(v=>'<td>'+pct(v)+'</td>').join('')+'</tr>').join('');
 let ref=rows.find(r=>r.name==='V_lambda0');
 $('familyDelta').innerHTML=header+(ref?rows.filter(r=>r.name.startsWith('V_')&&r.name!==ref.name).map(r=>'<tr><td>'+r.name+'</td>'+r.values.map((v,j)=>{let pp=100*(v-ref.values[j]);return '<td>'+(pp>=0?'+':'')+pp.toFixed(3)+' pp</td>'}).join('')+'</tr>').join(''):'');
 let c=$('families'),d=devicePixelRatio,w=c.clientWidth,h=340;c.width=w*d;c.height=h*d;let x=c.getContext('2d');x.scale(d,d);x.font='12px system-ui';let colors=['#547aa5','#18a999','#7d6fbd','#e9a03b','#c7658e','#a08a6a'];
 let left=120,right=w-30,top=35,bottom=285;
 for(let t=0;t<=100;t+=20){let px=left+(right-left)*t/100;x.strokeStyle='#35465b';x.beginPath();x.moveTo(px,top-10);x.lineTo(px,bottom);x.stroke();x.fillStyle='#afc1d2';x.fillText(t+'%',px-10,bottom+18)}
 rows.forEach((r,i)=>{let y=top+i*(bottom-top)/Math.max(1,rows.length);x.fillStyle='#e4edf5';x.textAlign='right';x.fillText(r.name,left-10,y+17);x.textAlign='left';let at=left;r.values.forEach((v,j)=>{let width=(right-left)*v;x.fillStyle=colors[j];x.fillRect(at,y,width,24);if(width>45){x.fillStyle='white';x.textAlign='center';x.fillText((100*v).toFixed(1)+'%',at+width/2,y+17);x.textAlign='left'}at+=width})});
 familyBlocks.forEach((b,i)=>{let px=left+i*(right-left)/6;x.fillStyle=colors[i];x.fillRect(px,320,9,9);x.fillStyle='#dce6ef';x.fillText(b.label,px+13,329)});
}
const drawFresh=plot;plot=function(results){drawFresh(results);openings(results);};
</script>'''
HTML=HTML.replace('__FAMILY_BLOCKS__',json.dumps(BLOCKS))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--port',type=int,default=18799);a=p.parse_args()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload=json.dumps(state(a.root)).encode() if self.path.startswith('/data') else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json' if self.path.startswith('/data') else 'text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(payload)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
