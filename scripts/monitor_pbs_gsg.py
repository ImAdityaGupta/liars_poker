"""Small live GSG dashboard: current stage, scores, CIs and cumulative curves."""
import argparse,json,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from plotly.offline import get_plotlyjs

PAGE='''<!doctype html><html><head><meta charset="utf-8"><title>GSG · all block roots</title>
<style>body{font:16px system-ui;margin:24px auto;max-width:1250px;background:#101722;color:#e3edf8}h1{font-size:27px}.card{background:#192433;border:1px solid #30445c;border-radius:12px;padding:18px;margin:16px 0}p{line-height:1.5}.muted{color:#aabbd0}.plots{display:grid;grid-template-columns:1fr 1fr}.plot{height:390px;min-width:0}td,th{padding:10px 16px;text-align:left;border-bottom:1px solid #30445c}table{width:100%;border-collapse:collapse}progress{width:100%;height:16px}pre{white-space:pre-wrap;font-size:13px}a{color:#82caff}@media(max-width:800px){.plots{display:block}body{margin:12px}}</style>
<script src="/plotly.js"></script></head><body><h1>Grow–solve–grow · opening and every later block</h1>
<p class="muted">HALF0 leaves · full four-ply base · three growth passes · approximately 2× base edges · reach + deviation selection · final 512-update private-iterate policy</p>
<div class="card"><h2 id="stage">Connecting…</h2><p id="detail"></p><progress id="bar" max="1"></progress><p id="fresh" class="muted"></p><p id="eta"></p></div>
<div class="card"><h2>Whole-game scores</h2><p>Candidate win rates, both seats. Exact compatible-hand integration and independent hybrid rollout action controls (fixed coefficient 1). These are fixed-opponent matches; D1(N006) is not a fresh attacker against GSG.</p><p id="sampleWarning" style="color:#ffd38a">Results pending.</p><p><b>How to read these graphs:</b> X = number of completed evaluation trajectories included in that opponent/seat estimate. Y = cumulative mean GSG win rate, with variance reduction. Each point includes the preceding samples; error bars show nominal 95% Monte Carlo intervals. This is evaluation of one fixed search recipe, not training progress or CFR update count.</p><p id="sampleProgress" class="muted"></p>
<table><thead><tr><th>Opponent</th><th>P1 wins [95% CI]</th><th>P2 wins [95% CI]</th></tr></thead><tbody id="scores"></tbody></table>
<div class="plots"><div class="plot" id="p1"></div><div class="plot" id="p2"></div></div><p class="muted">Interim confidence intervals are descriptive. Drag to zoom, scroll to zoom, double-click to reset. Axis ticks update on zoom.</p></div>
<div class="card"><h2>Opening growth</h2><div id="growth"></div><p>Reach is measured under each selection solve; successive rows are not additive. Deviation scores use the maximum of two unilateral-response distributions.</p></div>
<div class="card"><h2>Run contract / recent event</h2><pre id="config"></pre></div>
<script>const $=id=>document.getElementById(id),fmt=x=>Number(x).toFixed(3);let fetching=false;
async function refresh(){if(fetching)return;fetching=true;try{const d=await(await fetch('/api/state')).json(),event=d.status||{},query=event.kind==='frozen_attacker_query',s=query?(d.context||event):event,r=d.results||{};
$('stage').textContent=String(s.kind||'Waiting').replaceAll('_',' ')+(query?' · computing frozen-attacker reply':'')+(d.alive?'':' · worker not running');
$('detail').textContent=[s.last!==undefined?'latest claim '+(s.last+1):'',s.stage!==undefined?'growth '+(s.stage+1)+'/3':'',s.edges?Number(s.edges).toLocaleString()+' edges':'',s.update?'update '+s.update+'/'+s.updates:'',s.opponent,s.seat!==undefined?'P'+(s.seat+1):'',s.game!==undefined?'trajectory '+(s.game+1):'',(r.completed||0)+' / '+(r.total||256)+' scored'].filter(Boolean).join(' · ');
$('bar').value=s.updates?(s.update||0)/s.updates:r.total?(r.completed||0)/r.total:0;
$('fresh').textContent='Event '+(event.utc||'pending')+' · fetched '+new Date().toLocaleTimeString();
$('eta').textContent=event.error||(query?'Attacker query at latest claim '+((event.last??-1)+1)+'. Scoring continues after this fixed-opponent reply is computed.':((s.seconds&&s.update)?'Solve plus interleaved scoring: '+(s.seconds/60).toFixed(1)+' min elapsed. Remaining time depends on new attacker queries; update count alone is not a reliable ETA.':''));
$('sampleProgress').textContent='Opening blocks processed: '+(d.opening_processed||0)+' / '+(r.total||256)+'. Whole games completed: '+(r.completed||0)+' / '+(r.total||256)+'. Planned: 64 trajectories per opponent per seat.';
$('sampleWarning').textContent=r.completed===r.total&&r.total?'Scheduled sample complete. These intervals describe Monte Carlo uncertainty, not attacker strength.':'PRELIMINARY / SELECTED SAMPLE: early-ending games finish first. Current means and CIs do not yet estimate full-policy strength reliably. Variance reduction does not remove this completion bias.';
const cell=v=>v?fmt(v.win_percent)+'% '+(v.ci95?'['+v.ci95.map(fmt).join(', ')+']':'[pending]')+' · n='+v.n:'Pending';
$('scores').innerHTML=Object.entries(r.scores||{}).map(([op,z])=>'<tr><td>'+op+'</td><td>'+cell(z['0'])+'</td><td>'+cell(z['1'])+'</td></tr>').join('');
for(let seat=0;seat<2;seat++){const traces=Object.entries(r.curves||{}).map(([op,z])=>({x:(z[seat]||[]).map(v=>v.n),y:(z[seat]||[]).map(v=>v.win_percent),name:op,mode:'lines+markers',error_y:{type:'data',array:(z[seat]||[]).map(v=>v.ci95[1]-v.win_percent),visible:true}}));
Plotly.react('p'+(seat+1),traces,{title:{text:'GSG as P'+(seat+1)+' — cumulative evaluation'},paper_bgcolor:'#192433',plot_bgcolor:'#192433',font:{color:'#e3edf8'},margin:{l:80,r:20,t:65,b:105},xaxis:{title:{text:'Completed evaluation trajectories (n)<br>per opponent, in this seat',standoff:15},automargin:true,gridcolor:'#34475d',minor:{showgrid:true,gridcolor:'#25364a'},tickformat:',d'},yaxis:{title:{text:'Estimated GSG win rate (%)',standoff:12},automargin:true,gridcolor:'#34475d',minor:{showgrid:true,gridcolor:'#25364a'},ticksuffix:'%'},uirevision:'gsg',dragmode:'zoom',legend:{orientation:'h',y:1.08},shapes:[{type:'line',xref:'paper',x0:0,x1:1,y0:50,y1:50,line:{color:'#8b9cb1',dash:'dot'}}]},{responsive:true,scrollZoom:true,displaylogo:false});}
const z=d.topology||{};$('growth').innerHTML='<p>Base '+Number(z.base_edges||1024235).toLocaleString()+' edges → final '+(z.edges?Number(z.edges).toLocaleString():'pending')+'; frontier depths '+(z.boundary_depths||[]).join(', ')+'</p><table><tr><th>Pass</th><th>Edges before growth</th><th>Selected histories</th><th>Ordinary reach</th><th>Deviation score</th></tr>'+((z.stages||[]).map(v=>'<tr><td>'+(v.stage+1)+'</td><td>'+Number(v.edges).toLocaleString()+'</td><td>'+v.selected+'</td><td>'+fmt(100*v.ordinary_reach)+'%</td><td>'+fmt(100*v.deviation_reach)+'%</td></tr>').join(''))+'</table>';
$('config').textContent=JSON.stringify({recipe:d.manifest?.recipe,updates:d.manifest?.updates,latest:s},null,2);
}catch(e){$('stage').textContent='Connection error';$('fresh').textContent=String(e);}finally{fetching=false;}}
refresh();setInterval(refresh,5000);</script></body></html>'''

def main(a):
    root=Path(a.out);js=get_plotlyjs().encode()
    def read(name):
        try:return json.loads((root/name).read_text())
        except (OSError,ValueError):return None
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path=self.path.split('?')[0]
            if path=='/api/state':
                pid=(read('worker_pid.json') or {}).get('pid',-1)
                status=Path(f'/proc/{pid}/status');alive=status.exists() and 'Z (zombie)' not in status.read_text()
                context=None;current=read('status.json');topology=read('opening_topology.json')
                if topology:topology.pop('extensions',None)
                if current and current.get('kind')=='frozen_attacker_query':
                    try:
                        with (root/'events.jsonl').open('rb') as f:
                            f.seek(0,2);f.seek(max(0,f.tell()-131072));lines=f.read().decode().splitlines()
                        for line in reversed(lines):
                            try:row=json.loads(line)
                            except ValueError:continue
                            if row.get('kind') in ('opening_trajectory','trajectory_start'):
                                context=row;break
                    except OSError:pass
                data=json.dumps(dict(status=current,context=context,opening_processed=sum(1 for _ in (root/'states').glob('*.pt')),results=read('results.json'),manifest=read('manifest.json'),
                    topology=topology,alive=alive,now=time.time())).encode();kind='application/json'
            elif path=='/plotly.js':data=js;kind='application/javascript'
            else:data=PAGE.encode();kind='text/html; charset=utf-8'
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','max-age=86400' if path=='/plotly.js' else 'no-store');self.end_headers();self.wfile.write(data)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('0.0.0.0',a.port),Handler).serve_forever()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_gsg_20261118');p.add_argument('--port',type=int,default=18810);main(p.parse_args())
