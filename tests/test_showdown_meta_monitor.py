import json
from scripts.showdown_meta_monitor_v2 import bundle,LOG_CACHE

def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))

def test_durable_results_override_stale_yield_fields(tmp_path):
    put(tmp_path/'config.json',dict(updates=2000,diagnostic_updates=1000,eval_games=65536,max_meta=4,seat_order=[1,0]))
    put(tmp_path/'rotation.json',dict(stage='running',allocation='meta',meta_only=True))
    put(tmp_path/'status.json',dict(stage='yielded',solve='p2_01',cfr_iteration=235,games_done=57344))
    for name in ('selfplay','call_p1','call_p2','d1_p2_00'):
        put(tmp_path/'columns'/name/'manifest.json',dict(shape=[864501,4896],complete=True))
    put(tmp_path/'columns/d1_p1_00/manifest.json',dict(shape=[864501,4896],complete=False))
    put(tmp_path/'columns/d1_p1_00/progress.json',dict(completed_histories=204800))
    for name,n in [('attack_p2_00',1000),('p2_01',2000)]:
        p=tmp_path/'solves'/name/'updates.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(dict(iteration=n,seconds=2.7))+'\n')
        put(p.parent/'complete.json',dict(iteration=n))
    for name,score in [('attack_p2_00',.63108),('p2_01',.65628)]:
        put(tmp_path/'evaluations'/name/'summary.json',dict(target=1,games=65536,win_rate=score,low=score-.002,high=score+.002))
    d=bundle(tmp_path)['views']['meta']
    assert d['current']['name']=='d1_p1_00'
    assert d['current']['done']==204800 and d['current']['state']=='In progress'
    c=next(c for c in d['comparisons'] if c['target']==1 and c['iteration']==1)
    assert c['direct']['games']==65536 and c['strong'] is None
    assert next(t for t in d['tasks'] if t['kind']=='solve' and t['name']=='p2_01')['complete']

def test_elapsed_column_time_accumulates_across_resumes(tmp_path):
    path=tmp_path/'rotation.log'
    records=[dict(column='x',active_seconds=t,fresh_histories=n) for t,n in [(10,100),(20,200),(5,100),(9,200)]]
    path.write_text(''.join(json.dumps(r)+'\n' for r in records))
    put(tmp_path/'columns/x/manifest.json',dict(shape=[1000,1],complete=False))
    assert bundle(tmp_path)['views']['meta']['columns'][0]['seconds']==29
    assert bundle(tmp_path)['views']['meta']['columns'][0]['seconds']==29
    with path.open('a') as f:f.write(json.dumps(dict(column='x',active_seconds=12,fresh_histories=300))+'\n')
    assert bundle(tmp_path)['views']['meta']['columns'][0]['seconds']==32
