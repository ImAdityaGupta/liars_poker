"""Read-only rotation overview plus the existing per-policy score dashboard."""
import argparse
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import time
import threading
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from liars_poker.eval.neural_run_monitor import HTML, payload, read_json, gpu_status, evaluation_rows
from scripts.run_showdown_rotation import ALL_RUNS as ALLOCATIONS

QUEUE_HTML = '''<section><h2>Rotating training queue</h2>
<p id="rotationStatus">Loading queue...</p><div id="rotationRows" class="scroll"></div>
<p id="comparisonLegend"></p>
<div class="axis-controls"><label>View game <select id="allocation"><option value="active" selected>Active game (follow queue)</option>'''+''.join(
    f'<option value="{n}">{n}</option>' for n in (*ALLOCATIONS, '2v2'))+'''</select></label></div>
<p>75 minutes per visit. First 500 updates at 1M edges, then 2M/update.
After two queue cycles: 4M/update. Publications every 2B edges (1,000 updates at 2M;
500 at 4M), after finishing the pending publication. O4 + 1,048,576 games per seat.
Fresh 2v3-hybrid: 1M/update to 500, 2M to 1,500, then 4M; publication every 500 updates.</p></section>'''


def page(games=None, visit_minutes=75):
    html = HTML.replace('TWO CARDS EACH', 'ROTATING ALLOCATIONS').replace('six-rank 2v2', 'six-rank queue')
    queue_html=QUEUE_HTML
    if games:
        start=queue_html.index('<option value="active"')
        end=queue_html.index('</select>',start)
        queue_html=queue_html[:start]+'<option value="active" selected>Active game (follow queue)</option>'+''.join(f'<option value="{n}">{n}</option>' for n in games)+queue_html[end:]
        start=queue_html.index('<p>75 minutes')
        queue_html=queue_html[:start]+f'<p>{visit_minutes:g} minutes per visit, alternating repeatedly. First four public decisions tabular; neural suffix. Fresh 1M edges/update to update 500, 2M to 1,500, then 4M. O4 + 1,048,576 evaluation games per seat every 500 updates. Visits finish at a resumable boundary.</p></section>'
    html = html.replace('<div class="grid">', queue_html+'<div class="grid">', 1)
    html = html.replace('<div class="grid">', '''<section id="forkComparison" hidden>
<h2>4v5 recipe comparison · D1 gap</h2>
<p>Shared training history in grey; control in gold; lower LR in blue; more regret fitting in green. Error bars show 95% sampling CIs. Branch lines start at the last evaluated common policy, before the fork at update 37,408.</p>
<div class="chart-controls"><button data-zoom="forkChart" data-action="xin">X +</button><button data-zoom="forkChart" data-action="xout">X −</button><button data-zoom="forkChart" data-action="yin">Y +</button><button data-zoom="forkChart" data-action="yout">Y −</button><button data-reset-chart="forkChart">Reset</button></div>
<canvas id="forkChart" tabindex="0" aria-label="4v5 shared history and three recipe branches"></canvas>
<p id="forkScores"></p></section><div class="grid">''',1)
    html = html.replace('function render(d){latest=d;', '''function render(d){latest=d;
 const rotation=d.rotation||{},active=rotation.allocation||'none';
 $('rotationStatus').textContent='Queue: '+(rotation.stage||'preparing')+' | Active: '+active+
 ' | Visit '+((rotation.visit||0)+1)+(rotation.visit_started_unix?' | Elapsed '+(((d.server_unix||Date.now()/1000)-rotation.visit_started_unix)/60).toFixed(1)+' min':'');
 if(d.hybrid_insertion&&d.hybrid_insertion.stage==='waiting_for_3v3_visit')$('rotationStatus').textContent+=' | Next: fresh 2v3-hybrid';
 $('rotationRows').innerHTML=table(['Game','Status','Updates','Measured training','Traversal batch','Latest D1 gap'],
 (d.allocations||[]).map(r=>[r.name,r.stage,num(r.iteration),secs(r.training_s),num(r.batch),percent(r.gap)]));
 document.querySelector('h1').textContent='Neural CFR+ / '+d.selected;
 $('comparisonLegend').innerHTML=d.comparison?'<b>'+d.comparison.label+' comparison:</b> hybrid gap gold; neural baseline gap purple. Seat scores: hybrid P1 green / P2 blue; neural P1 orange / P2 purple. Both have 95% sampling CIs. X-axis uses each run independently: updates or cumulative sampled edges; these are independent fresh runs.':'';
 ''')
    # All views arrive together. A selection performs no network or disk work.
    start=html.index('async function refresh(){')
    # Replace only fetching; preserve the chart interaction setup that follows it.
    end=html.index('function attachZoom(){',start)
    html=html[:start]+'''let viewBundle=null;
function showSelectedView(){
 if(!viewBundle)return;
 const requested=$('allocation').value;
 const name=requested==='active'?viewBundle.active:requested;
 const d=viewBundle.views[name];if(!d)return;
 render(d);
 $('updated').textContent='Data as of '+new Date(d.updated_unix*1000).toLocaleTimeString()+' · background refresh every 10 seconds';
}
async function refresh(){try{
 const response=await fetch('/views',{cache:'no-store',signal:AbortSignal.timeout(10000)});
 if(!response.ok)throw Error(response.status);
 viewBundle=await response.json();showSelectedView();
}catch(e){$('error').textContent='Dashboard connection: '+e}finally{setTimeout(refresh,10000)}}
$('allocation').addEventListener('change',()=>{chartViews.clear();showSelectedView()});
'''+html[end:]
    html = html.replace("const rows=d.evaluations||[];", "renderForkComparison();const rows=d.evaluations||[],baseline=d.comparison?.evaluations||[];")
    html = html.replace('let viewBundle=null;', '''let viewBundle=null;
function renderForkComparison(){
 const views=viewBundle?.views||{},names=['4v5-control','4v5-lower-lr','4v5-more-regret'];
 const visible=names.some(n=>views[n]);$('forkComparison').hidden=!visible;if(!visible)return;
 const prefix=(views['4v5-hybrid']?.evaluations||[]).filter(r=>r.iteration<=37408),anchor=prefix.at(-1);
 const point=r=>({x:xValue(r),y:r.exploitability_estimate,ci:r.low!=null&&r.high!=null?[r.low,r.high]:null});
 const palette=['#e7bc69','#69adff','#60ddba'];
 const series=[{color:'#a3adbc',points:prefix.map(point)}];
 const labels=['Control','Lower LR','More regret fitting'];
 $('forkScores').innerHTML=names.map((name,i)=>{
   const rows=(views[name]?.evaluations||[]).filter(r=>r.iteration>37408);
   series.push({color:palette[i],points:[...(anchor?[anchor]:[]),...rows].map(point)});
   const last=rows.at(-1);return '<span style="color:'+palette[i]+'">'+labels[i]+': '+(last?ci(last.exploitability_estimate,[last.low,last.high])+' at '+num(last.iteration):'awaiting first evaluation')+'</span>';
 }).join(' · ');
 chart('forkChart',series);
}
''')
    html = html.replace("chart('gapChart',[", "chart('gapChart',[{color:'#bb99ee',points:baseline.map(r=>({x:xValue(r),y:r.exploitability_estimate,ci:r.low!=null&&r.high!=null?[r.low,r.high]:null}))},")
    html = html.replace("chart('seatChart',[", "chart('seatChart',[{color:'#e6a04b',points:baseline.map(r=>({x:xValue(r),y:r.target_p1_win,ci:r.target_p1_ci95}))},{color:'#bb99ee',points:baseline.map(r=>({x:xValue(r),y:r.target_p2_win,ci:r.target_p2_ci95}))},")
    html = html.replace('canvas{display:block;width:100%;height:310px}', 'canvas{display:block;width:100%;height:310px;touch-action:none;cursor:crosshair}')
    html = html.replace('.axis-controls select{', '.reset-zoom{padding:8px;background:#22344d;border:1px solid #3c506b;color:var(--text);border-radius:8px;font:inherit;cursor:pointer}.reset-zoom:hover{background:#304967}.axis-controls select{')
    return html


def data(root, selected, games=None, machine=None):
    state = read_json(root/'rotation.json')
    if selected == 'active':
        selected = state.get('allocation') or (games[0] if games else '3v3')
    run = root / selected
    history = None
    if selected == '2v2':
        run = ROOT/'artifacts/showdown_rank6_2v2_2m_20261028'
        history = ROOT/'artifacts/showdown_rank6_2v2_1m_20261028'
    result = payload(run, history_run=history, include_machine=False)
    result['gpu']=gpu_status() if machine is None else machine
    baseline_name=selected.removesuffix('-hybrid')
    if selected.endswith('-hybrid') and (root/baseline_name).is_dir():
        baseline=payload(root/baseline_name,include_machine=False)
        roots={row['iteration']:row.get('cumulative_roots') for row in baseline.get('training_curve',[])}
        baseline_rows=evaluation_rows(root/baseline_name)
        for row in baseline_rows:
            row['cumulative_roots']=roots.get(row.get('iteration'))
        result['comparison']=dict(label=baseline_name+' neural (parked)',evaluations=baseline_rows)
    dispositions = read_json(root/'active_allocations.json').get('dispositions', {})
    errors={}
    if (root/'errors.jsonl').exists():
        for line in (root/'errors.jsonl').read_text().splitlines():
            try:
                error=json.loads(line);errors[error['allocation']]=error['error']
            except (ValueError,KeyError):pass
    rows = []
    for name in (games or ALLOCATIONS):
        path = root/name
        s = read_json(path/'summary.json')
        tuning = read_json(path/'warm_batch_tuning/selected.json') or read_json(root/('tuning_'+name)/'selected.json')
        scores = sorted((read_json(p) for p in (path/'sampled_evaluation').glob('*/summary.json')),
                        key=lambda x:x.get('iteration',0))
        stage=dispositions.get(name) or (state.get('stage') if state.get('allocation')==name else s.get('status','queued'))
        goal=read_json(path/'stopped_at_gap_goal.json')
        if goal:
            stage=f"Parked: D1 gap <= {100*goal['threshold']:g}% at {goal['iteration']}"
        if not s and name in errors and state.get('allocation')!=name:
            stage='Preflight failed; retry next visit'
        rows.append(dict(name=name, stage=stage,
                         iteration=s.get('iteration',0), training_s=s.get('measured_training_s',0),
                         batch=tuning.get('batch'), gap=scores[-1].get('exploitability_estimate') if scores else None))
    result.update(rotation=state, allocations=rows, selected=selected, server_unix=time.time(), hybrid_insertion=read_json(root/'hybrid_insertion.json'))
    precision=read_json(root/'fork_precision_status.json')
    if precision.get('stage') in ('waiting_for_checkpoint','evaluating'):
        result['rotation']={**state,'stage':'precision backfill '+precision['stage'],
                            'allocation':precision.get('name',state.get('allocation'))}
        if precision.get('stage')=='evaluating' and precision.get('name')==selected:
            result['status']={**result.get('status',{}),'publication_loop':dict(stage='evaluating',boundary=precision['iteration'],games_per_seat=precision['games_per_seat'])}
    return result


def compact_view(view, curve_limit=256):
    """Send all evaluation points, but only screen-sized training diagnostics."""
    result=dict(view)
    curve=view.get('training_curve',[])
    if len(curve)>curve_limit:
        # Keep endpoints and each seat's extrema per bucket. Full logs stay on disk.
        selected={0,len(curve)-1}
        buckets=max(1,(curve_limit-2)//4)
        for bucket in range(buckets):
            indices=range(1+(len(curve)-2)*bucket//buckets,
                          1+(len(curve)-2)*(bucket+1)//buckets)
            for seat in (0,1):
                valid=[i for i in indices if curve[i].get('edges') and curve[i]['edges'][seat] is not None]
                if valid:
                    selected.add(min(valid,key=lambda i:curve[i]['edges'][seat]))
                    selected.add(max(valid,key=lambda i:curve[i]['edges'][seat]))
        result['training_curve']=[curve[i] for i in sorted(selected)]
    fields=('iteration','cumulative_roots','cumulative_sampled_claim_edges','games_per_seat',
            'exploitability_estimate','low','high','target_p1_win','target_p2_win',
            'target_p1_ci95','target_p2_ci95','training_min')
    def scores(rows):return [{k:row[k] for k in fields if k in row} for row in rows]
    if 'evaluations' in view:result['evaluations']=scores(view['evaluations'])
    if view.get('comparison'):
        result['comparison']={**view['comparison'],'evaluations':scores(view['comparison'].get('evaluations',[]))}
    return result


class ViewCache:
    """Publish complete immutable responses; HTTP requests never scan run files."""
    def __init__(self,root,games):
        self.root,self.games=root,tuple(games)
        self.responses={}

    def refresh(self):
        machine=gpu_status()
        views={name:compact_view(data(self.root,name,self.games,machine=machine)) for name in self.games}
        active=read_json(self.root/'rotation.json').get('allocation')
        precision=read_json(self.root/'fork_precision_status.json')
        if precision.get('stage')=='evaluating':active=precision.get('name',active)
        if active not in views:active=self.games[0]
        documents={**views,'active':views[active],'/views':dict(active=active,views=views)}
        responses={}
        for key,document in documents.items():
            raw=json.dumps(document,separators=(',',':')).encode()
            responses[key]=(raw,gzip.compress(raw,compresslevel=3))
        self.responses=responses

    def update_forever(self):
        while True:
            time.sleep(5)
            try:self.refresh()
            except Exception as error:print('Dashboard refresh failed; retaining dated snapshot: '+str(error),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--port',type=int,default=18804)
    p.add_argument('--games',nargs='+',choices=ALLOCATIONS)
    p.add_argument('--visit-minutes',type=float,default=75)
    a=p.parse_args()
    html=page(a.games,a.visit_minutes).encode()
    cache=ViewCache(a.root,a.games or (*ALLOCATIONS,'2v2'))
    cache.refresh()
    threading.Thread(target=cache.update_forever,daemon=True).start()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url=urlsplit(self.path)
            compressed=False
            if url.path=='/':
                content=html;ctype='text/html; charset=utf-8'
            elif url.path in ('/data','/views'):
                selected='/views' if url.path=='/views' else parse_qs(url.query).get('game',['active'])[0]
                responses=cache.responses
                if selected not in responses:
                    self.send_error(400);return
                compressed='gzip' in self.headers.get('Accept-Encoding','')
                content=responses[selected][int(compressed)];ctype='application/json'
            else:
                self.send_error(404);return
            self.send_response(200)
            self.send_header('Content-Type',ctype)
            self.send_header('Cache-Control','no-store')
            self.send_header('Vary','Accept-Encoding')
            if compressed:self.send_header('Content-Encoding','gzip')
            self.send_header('Content-Length',str(len(content)))
            self.end_headers();self.wfile.write(content)
        def log_message(self,*args):
            pass
    with ThreadingHTTPServer(('127.0.0.1',a.port),Handler) as server:
        server.serve_forever()


if __name__=='__main__':
    main()
