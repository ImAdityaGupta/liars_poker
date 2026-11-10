"""One read-only screen/learning dashboard, using the established plot controls."""
import sys,json,time,argparse,threading
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from plotly.offline import get_plotlyjs
from scripts.monitor_pbs_seat_dual import HTML,RoundProgress

PANEL='''<section><h2>Frozen B replay: representation screen</h2><p class="muted">Models selected on validation error and search cost. Test errors are bootstrap-target prediction errors, not exploitability. All candidates retain full belief information. Warm candidates preserve B18 predictions before fitting.</p><p id="source_reference"></p><div class="scroll"><table><thead><tr><th>Candidate / seed</th><th>Validation RMSE</th><th>Test RMSE</th><th>Test P1 / P2</th><th>Fit seconds</th><th>Parameters</th></tr></thead><tbody id="screenrows"></tbody></table></div><div id="screenplot" class="plot"></div></section>'''
JS='''
 const screen=data.screen||{},candidates=screen.candidates||[];
 $('source_reference').textContent=data.source_reference?.test?'Original trained B18: validation '+fmt(data.source_reference.validation.all.weighted_rmse,4)+'; held-out test '+fmt(data.source_reference.test.all.weighted_rmse,4)+'. This source has much more prior training than fresh screen models.':'';
 $('screenrows').innerHTML=candidates.map(r=>'<tr><td>'+r.candidate+' / '+r.seed+'</td><td>'+fmt(r.fit.rmse.all,4)+'</td><td>'+fmt(r.test.all.weighted_rmse,4)+'</td><td>'+r.test.all.weighted_seat_rmse.map(x=>fmt(x,4)).join(' / ')+'</td><td>'+fmt(r.fit.seconds,1)+'</td><td>'+fmt(r.parameters,0)+'</td></tr>').join('');
 let sl=layout('Belief-weighted RMSE (signed utility)');sl.xaxis.title.text='Representation / seed';sl.xaxis.type='category';sl.barmode='group';
 Plotly.react('screenplot',[['Validation',r=>r.fit.rmse.all,'#67e8c4'],['Test',r=>r.test.all.weighted_rmse,'#6eb8ff']].map(([name,get,color])=>({type:'bar',name,x:candidates.map(r=>r.candidate+'/'+r.seed),y:candidates.map(get),marker:{color}})),sl,options);
 $('title').textContent=c.title||'A | PBS representation research';
 $('recipe').textContent=c.description||'Screening B replay; training on GPU B continues independently.';
 if(s.candidate)$('stage').textContent='Candidate '+s.candidate+(s.seed!=null?' / seed '+s.seed:'')+' | '+$('stage').textContent;
'''
PAGE=HTML.replace('<details><summary>Active recipe and storage</summary>',
    '<details ontoggle="if(this.open)Plotly.Plots.resize(document.getElementById(\'screenplot\'))"><summary>Frozen representation screen: results and measurements</summary>'+PANEL+'</details><details><summary>Active recipe and storage</summary>').replace(
    "$('config').textContent=JSON.stringify(c,null,2);", "$('config').textContent=JSON.stringify(c,null,2);"+JS)


def main(a):
    screen=Path(a.screen);learn=Path(a.learning);js=get_plotlyjs().encode();progress=RoundProgress(learn/'events.jsonl')
    screen_cache={}
    def read(path):
        try:return json.loads(path.read_text())
        except (OSError,ValueError):return {}
    def screen_summary():
        path=screen/'results.json'
        try:stamp=path.stat().st_mtime_ns
        except OSError:return {}
        if screen_cache.get('stamp')!=stamp:
            raw=read(path);rows=[]
            for r in raw.get('candidates',[]):
                rows.append(dict(candidate=r['candidate'],seed=r['seed'],parameters=r['parameters'],
                    fit=dict(seconds=r['fit']['seconds'],rmse=dict(all=r['fit']['rmse']['all'])),
                    test=dict(all=dict(weighted_rmse=r['test']['all']['weighted_rmse'],
                        weighted_seat_rmse=r['test']['all']['weighted_seat_rmse']))))
            screen_cache.update(stamp=stamp,value=dict(candidates=rows))
        return screen_cache['value']
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/plotly.js':body=js;kind='application/javascript'
            elif self.path=='/data':
                active=(learn/'summary.json').exists();folder=learn if active else screen
                s=read(folder/'summary.json');s.update(config=read(folder/'config.json'),status=read(folder/'status.json'),
                    live=read(folder/'evaluation_progress.json'),screen=screen_summary(),source_reference=read(screen/'source_reference_cpu.json'),server_time=time.time())
                match_status=screen/'matches/status.json'
                if not active and match_status.exists() and match_status.stat().st_mtime>(folder/'status.json').stat().st_mtime:
                    s['status']=read(match_status)
                    s['evaluations']=[dict(read(p),label=p.parent.name) for p in sorted((screen/'matches').glob('*/result.json'))]
                s['in_progress']=progress.read(s.get('active',{}).get('round',0)) if active else {}
                body=json.dumps(s).encode();kind='application/json'
            else:body=PAGE.encode();kind='text/html; charset=utf-8'
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','public, max-age=86400' if self.path=='/plotly.js' else 'no-store');self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('0.0.0.0',a.port),Handler).serve_forever()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--screen',default='artifacts/pbs55_representation_screen_20261110')
    p.add_argument('--learning',default='artifacts/pbs55_representation_learning_20261110');p.add_argument('--port',type=int,default=18805)
    main(p.parse_args())
