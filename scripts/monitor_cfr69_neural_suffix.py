"""Read-only, dependency-free dashboard for frozen-prefix neural CFR+."""
import argparse,gzip,json,os,time
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler

PAGE=r'''<!doctype html><html><head><meta charset="utf-8"><title>M10 + R06 neural suffix</title><style>
body{font:15px system-ui;background:#101b26;color:#dfebf5;margin:32px auto;max-width:1300px;padding:0 20px}h1{font-size:28px;margin-bottom:8px}.muted{color:#a9bac9}section{background:#182635;border:1px solid #304253;border-radius:12px;padding:20px;margin:18px 0}.cards{display:flex;gap:30px;flex-wrap:wrap}.big{font-size:25px;color:#67dcc0}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:9px;border-bottom:1px solid #304253}svg{width:100%;height:auto}.row{display:grid;grid-template-columns:1fr 1fr;gap:18px}@media(max-width:900px){.row{grid-template-columns:1fr}}a{color:#67dcc0}#error{color:#ffad9e;white-space:pre-wrap}</style></head><body>
<h1>M10 + R06 · neural suffix CFR+</h1><div class="muted">First two decisions per player fixed. Both neural suffixes learn from fresh replay. Refreshes every 10 seconds.</div>
<section><div id="cards" class="cards">Loading live measurements...</div><p id="detail"></p><div id="error"></div></section>
<div class="row"><section><h2>P1 win rate vs its fresh D1</h2><div id="p1"></div></section><section><h2>P2 win rate vs its fresh D1</h2><div id="p2"></div></section></div>
<p class="muted">Bands show 95% sampling confidence intervals. D1 is a receding shallow attacker, not exact exploitability; its opening is particularly weak against P2. Baseline = same frozen M10/R06 prefixes followed by B.</p>
<section><h2>Whole-game scores</h2><p class="muted">Each column is the named player's win rate, with 95% sampling CI. R06+B and M10+B are fixed opponents: their saved first two decisions, followed by B.</p><div id="scores"></div></section>
<div class="row"><section><h2>Training edges / second</h2><div id="speed"></div></section><section><h2>Regret regression loss</h2><div id="loss"></div></section></div>
<p class="muted">Training charts show up to 500 historical updates plus the latest ten. Every evaluation snapshot is shown; complete training logs remain on disk.</p>
<section><h2>Recent updates</h2><div id="updates"></div></section>
<script>
const $=id=>document.getElementById(id),fmt=(x,n=2)=>Number.isFinite(x)?x.toFixed(n):'—',num=x=>x==null?'—':Number(x).toLocaleString();
function chart(id,series,percent=false){const W=560,H=250,L=55,R=15,T=20,B=35,pts=series.flatMap(s=>s.p);if(!pts.length){$(id).textContent='Awaiting completed evaluation';return;}let xmin=0,xmax=Math.max(1,...pts.map(p=>p.x)),lo=Math.min(...pts.map(p=>p.lo??p.y)),hi=Math.max(...pts.map(p=>p.hi??p.y));let pad=Math.max((hi-lo)*.15,percent?.5:.01);lo-=pad;hi+=pad;const x=v=>L+v/xmax*(W-L-R),y=v=>H-B-(v-lo)/(hi-lo)*(H-T-B);let s=`<svg viewBox="0 0 ${W} ${H}">`;for(let i=0;i<5;i++){let v=lo+(hi-lo)*i/4;s+=`<line x1="${L}" y1="${y(v)}" x2="${W-R}" y2="${y(v)}" stroke="#304253"/><text x="${L-8}" y="${y(v)+4}" text-anchor="end" fill="#a9bac9" font-size="11">${fmt(v,percent?1:2)}</text>`;}for(let i=0;i<5;i++){let v=xmax*i/4;s+=`<text x="${x(v)}" y="${H-12}" text-anchor="middle" fill="#a9bac9" font-size="11">${Math.round(v)}</text>`;}for(const a of series){s+=`<polyline fill="none" stroke="${a.color}" stroke-width="2" points="${a.p.map(p=>`${x(p.x)},${y(p.y)}`).join(' ')}"/>`;for(const p of a.p){if(p.lo!=null)s+=`<line x1="${x(p.x)}" x2="${x(p.x)}" y1="${y(p.lo)}" y2="${y(p.hi)}" stroke="${a.color}" stroke-width="3" opacity=".45"/>`;s+=`<circle cx="${x(p.x)}" cy="${y(p.y)}" r="3" fill="${a.color}"/>`;}}s+='</svg><div class="muted">CFR+ update · '+series.map(a=>`<span style="color:${a.color}">${a.name}</span>`).join(' / ')+'</div>';$(id).innerHTML=s;}
function table(id,heads,rows){$(id).innerHTML='<table><thead><tr>'+heads.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';}
let refreshing=false;
async function refresh(){if(refreshing)return;refreshing=true;try{const d=await(await fetch('/data',{cache:'no-store',signal:AbortSignal.timeout(20000)})).json(),s=d.status,t=d.training,last=t.at(-1)||{},e=d.evaluations;const state=d.alive?s.status:(s.status==='complete'||s.status==='paused'?s.status:'not running');$('cards').innerHTML=[['State',state||'starting'],['CFR+ update',num(s.iteration)],['Suffix edges',num(s.cumulative_sampled_claim_edges)],['GPU batches',(last.batches||[]).join(' / ')],['Free disk',fmt(d.free_gib,1)+' GiB']].map(([k,v])=>`<div><div class="muted">${k}</div><div class="big">${v}</div></div>`).join('');$('detail').textContent='Updated '+(s.updated_utc||'—')+' · '+(s.fit_step?'O4 player '+s.player+', step '+s.fit_step+'/'+s.fit_steps:s.roots?'Requested roots '+s.roots.join(' / '):'')+(d.eval_progress?.status==='evaluating'?' · evaluation P'+d.eval_progress.seat+' vs '+d.eval_progress.opponent+': '+num(d.eval_progress.games)+' / '+num(d.eval_progress.total):'');$('error').textContent=s.error||'';
for(let p=1;p<=2;p++)chart('p'+p,[{name:'average policy',color:p===1?'#67dcc0':'#78b7ff',p:e.filter(v=>v.metrics['P'+p+'_fresh_D1']).map(v=>{let q=v.metrics['P'+p+'_fresh_D1'];return{x:v.iteration,y:q.win*100,lo:q.ci95[0]*100,hi:q.ci95[1]*100}})}],true);
const scoreLabels={P1_prefix_B:'P1 vs R06+B',P2_prefix_B:'P2 vs M10+B'};
const keys=['P1_B','P1_J','P1_prefix_B','P1_fresh_D1','P2_B','P2_J','P2_prefix_B','P2_fresh_D1'];table('scores',['Snapshot',...keys.map(k=>scoreLabels[k]||k)],e.map(v=>[v.label,...keys.map(k=>{let q=v.metrics[k];return q?fmt(q.win*100,3)+'%<br><small>['+q.ci95.map(x=>fmt(x*100,3)).join(', ')+']</small>':'—'})]));
chart('speed',[{name:'sampled suffix edges/s',color:'#67dcc0',p:t.map(v=>({x:v.iteration,y:v.action_sampling.sampled_claim_edges/v.seconds}))}]);chart('loss',[0,1].map(p=>({name:'P'+(p+1),color:p?'#78b7ff':'#67dcc0',p:t.map(v=>({x:v.iteration,y:v.regret_loss[p]}))})));table('updates',['Update','Seconds','Roots P1 / P2','Edges','Replay strategy P1 / P2'],t.slice(-10).reverse().map(v=>[v.iteration,fmt(v.seconds),v.roots.map(num).join(' / '),num(v.action_sampling.sampled_claim_edges),v.strategy_buffer_sizes.map(num).join(' / ')]));}catch(e){$('error').textContent='Dashboard read error: '+e;}finally{refreshing=false;}}refresh();setInterval(refresh,10000);
</script></body></html>'''


def compact_training(rows):
    """Bound the live chart payload; preserve every evaluation and last ten updates."""
    step=max(1,(len(rows)+499)//500)
    indices=sorted(set(range(0,len(rows),step))|set(range(max(0,len(rows)-10),len(rows))))
    fields=('iteration','seconds','roots','batches','regret_loss','strategy_buffer_sizes')
    result=[]
    for i in indices:
        row=rows[i]
        out={k:row[k] for k in fields if k in row}
        out['action_sampling']={'sampled_claim_edges':row.get('action_sampling',{}).get('sampled_claim_edges',0)}
        if i==len(rows)-1:
            for key in ('tabular_p2','tabular_both'):
                if key in row:out[key]=row[key]
        result.append(out)
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--port',type=int,default=18795)
    ap.add_argument('--prefix-mode',choices=['both','p1','hybrid','fullhybrid'],default='both');a=ap.parse_args()
    page=PAGE
    page=page.replace('<div id="error"></div>', '<p id="live" class="muted"></p><div id="error"></div>')
    page=page.replace("$('error').textContent=s.error||'';",
        "$('error').textContent=s.error||'';$('live').textContent='Connected: '+new Date(d.server_time*1000).toLocaleTimeString()+' | Latest progress '+Math.round(d.activity_age_s)+'s ago. '+(s.status==='fitting_average'?'Fitting the average policy; CFR updates resume after fitting and evaluation.':s.status==='checkpointing'?'Evaluation finished; saving the training checkpoint'+(d.checkpoint_mib?' ('+fmt(d.checkpoint_mib,0)+' MiB written)':'')+'.':s.status==='evaluating'?'Completed opponent scores appear below as they arrive.':'');")
    page=page.replace('e.map(v=>[v.label,', "e.map(v=>[v.label+(v.partial?' (evaluating)':''),")
    if a.prefix_mode=='p1':
        page=page.replace("P1_prefix_B:'P1 vs R06+B'", "P1_prefix_B:'P1 vs B (control)'")
        page=page.replace('M10 + R06','M10 fixed P1')
        page=page.replace('First two decisions per player fixed. Both neural suffixes learn from fresh replay.',
            'P1: M10 for its first two decisions, neural thereafter. P2: unrestricted neural from its first decision. Fresh replay.')
        page=page.replace('Baseline = same frozen M10/R06 prefixes followed by B.',
            'Primary metric: P1 vs unrestricted fresh D1. Baseline P1 = M10+B; baseline P2 = pure B. P2 is an adapting training opponent, not a globally optimised P2 guarantee. P1_prefix_B duplicates P1_B; P2_prefix_B means P2 vs M10+B.')
        page=page.replace('Suffix edges','Training edges').replace('sampled suffix edges/s','sampled training edges/s')
        page=page.replace("+']</small>'", "+']</small>'+(q.delta_ci95?'<br><small>Change '+fmt(q.delta_vs_baseline*100,3)+' pp ['+q.delta_ci95.map(x=>fmt(x*100,3)).join(', ')+']</small>':'')")
    if a.prefix_mode=='hybrid':
        page=page.replace('M10 + R06','M10 + hybrid P2')
        page=page.replace('First two decisions per player fixed. Both neural suffixes learn from fresh replay.',
            'P1: first two decisions fixed to M10. P2: first two decisions learn in GPU tables, initially R06. Both later policies learn neurally. Averaged tables + averaged neural suffix are evaluated together.')
        page=page.replace('Baseline = same frozen M10/R06 prefixes followed by B.',
            'Baseline: M10+B for P1, R06+B for P2. P1_prefix_B = against R06+B; P2_prefix_B = against M10+B. All scores show the named player’s win rate. D1 is a diagnostic, not a guarantee.')
        page=page.replace('Suffix edges','Training edges').replace('sampled suffix edges/s','sampled training edges/s')
        page=page.replace("+']</small>'", "+']</small>'+(q.delta_ci95?'<br><small>Change '+fmt(q.delta_vs_baseline*100,3)+' pp ['+q.delta_ci95.map(x=>fmt(x*100,3)).join(', ')+']</small>':'')")
        page=page.replace('<section><h2>Recent updates</h2>', '<section><h2>P2 tabular learning</h2><div id="tabular"></div></section><section><h2>Recent updates</h2>')
        page=page.replace("const keys=['P1_B'", "const h=last.tabular_p2||{};table('tabular',['First / second P2 decision','Latest regret visits','Averaged hand rows','Latest average visits'],[0,1].map(i=>[i+1,num(h.regret_records?.[i]),num(h.average_rows?.[i]),num(h.average_records?.[i])]));const keys=['P1_B'")
    if a.prefix_mode=='fullhybrid':
        page=page.replace('M10 + R06','Fully trainable hybrid')
        page=page.replace('First two decisions per player fixed. Both neural suffixes learn from fresh replay.',
            'Both seats learn their first two decisions in GPU tables and all later decisions in neural networks. Initial policy: M10/R06 early play, B suffix. No decisions are frozen. Full/8/8 sampled traversal, exact CALL, 8M target edges/update.')
        page=page.replace('Baseline = same frozen M10/R06 prefixes followed by B.',
            'Baseline = initial M10/R06 + B. P1_prefix_B means against fixed R06+B; P2_prefix_B means against fixed M10+B. Published policies combine averaged tables with O4 neural suffixes. All CIs cover evaluation sampling only.')
        page=page.replace('Suffix edges','Training edges').replace('sampled suffix edges/s','sampled training edges/s')
        page=page.replace("+']</small>'", "+']</small>'+(q.delta_ci95?'<br><small>Change '+fmt(q.delta_vs_baseline*100,3)+' pp ['+q.delta_ci95.map(x=>fmt(x*100,3)).join(', ')+']</small>':'')")
        page=page.replace('<section><h2>Recent updates</h2>', '<section><h2>Early table learning: both seats</h2><div id="tabular"></div></section><section><h2>Recent updates</h2>')
        page=page.replace("const keys=['P1_B'", "const h=last.tabular_both||{};table('tabular',['Seat / decision','Latest regret visits','Averaged hand rows','Latest average visits'],['P1','P2'].flatMap(p=>[0,1].map(i=>[p+' / '+(i+1),num(h[p]?.regret_records?.[i]),num(h[p]?.average_rows?.[i]),num(h[p]?.average_records?.[i])])));const keys=['P1_B'")
    def read(path,default):
        try:return json.loads(path.read_text())
        except (OSError,ValueError):return default
    def lines(path):
        try:raw=path.read_text().splitlines()
        except OSError:return []
        rows=[]
        for line in raw:
            try:
                if line.strip():rows.append(json.loads(line))
            except ValueError:continue  # A writer may still be appending the last line.
        return rows
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith('/data'):
                import shutil
                status=read(a.run/'status.json',{});pid=read(a.run/'pid.json',{}).get('pid',0)
                alive=bool(pid and Path(f'/proc/{pid}').exists())
                evaluation=status.get('evaluation','baseline')
                eval_dir=a.run/'evaluations'/evaluation
                eval_progress=read(eval_dir/'progress.json',{})
                evaluations=lines(a.run/'evaluations.jsonl')
                metrics=read(eval_dir/'metrics.json',{})
                activity=[a.run/'status.json']
                if status.get('status')=='evaluating':
                    activity += [eval_dir/'progress.json',eval_dir/'metrics.json']
                    if metrics and not any(v['label']==evaluation for v in evaluations):
                        evaluations.append(dict(label=evaluation,
                            iteration=0 if evaluation=='baseline' else status.get('iteration',0),
                            metrics=metrics,partial=eval_progress.get('status')!='complete'))
                    if eval_progress.get('status')=='complete':status['status']='checkpointing'
                checkpoint=a.run/'latest_checkpoint.pt.zst.tmp'
                checkpoint_mib=0
                if checkpoint.exists():
                    activity.append(checkpoint)
                    checkpoint_mib=checkpoint.stat().st_size/1024**2
                now=time.time()
                training=lines(a.run/'training.jsonl')
                data=dict(status=status,alive=alive,training=compact_training(training),evaluations=evaluations,
                    training_total_rows=len(training),training_chart_sampled=len(training)>500,
                    eval_progress=eval_progress,free_gib=shutil.disk_usage(a.run).free/1024**3,
                    server_time=now,activity_age_s=max(0,now-max((p.stat().st_mtime for p in activity if p.exists()),default=now)),
                    checkpoint_mib=checkpoint_mib)
                body=json.dumps(data,separators=(',',':')).encode();kind='application/json'
            else:body=page.encode();kind='text/html; charset=utf-8'
            compressed='gzip' in self.headers.get('Accept-Encoding','')
            if compressed:body=gzip.compress(body,compresslevel=3)
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(body)));self.send_header('Vary','Accept-Encoding')
            if compressed:self.send_header('Content-Encoding','gzip')
            self.end_headers()
            try:self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError):pass
        def log_message(self,*args):pass
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()


if __name__=='__main__':main()
