"""Regression check: restart must not reset the displayed total build time."""
import json,sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.monitor_cfr69_two_reply import build_timing,HTML

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    events=[dict(target='M10',stage='build',status='running',started=100),
            dict(target='M10',stage='build',status='running',started=200)]
    (root/'events.jsonl').write_text('\n'.join(map(json.dumps,events)))
    progress=dict(completed=600,reused=500,seconds=100)
    result=build_timing(root,'M10',progress,300)
    assert result['wall_seconds']==200 and result['session_seconds']==100
    assert result['new_roots']==100 and result['roots_per_minute']==60
    assert result['restarted']
    events.append(dict(target='M10',stage='build',status='complete',seconds=150))
    (root/'events.jsonl').write_text('\n'.join(map(json.dumps,events)))
    assert build_timing(root,'M10',progress,900)['wall_seconds']==250
    assert build_timing(root,'B',{},900)['wall_seconds'] is None
folder=Path('artifacts/cfr69_machine_bench_20261026')
folder.mkdir(parents=True,exist_ok=True)
(folder/'two_reply_dashboard.html').write_text(HTML,encoding='utf-8')
print('Restart total, session-only throughput, completed timer and unstarted target passed')
