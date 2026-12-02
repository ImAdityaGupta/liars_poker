"""Validate new report links, frozen figures and attribution preservation."""
from pathlib import Path
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parents[1]
FILES=[ROOT/'docs/explainers/showdown_rank6_5v5_research_journey.md',
       ROOT/'docs/experiments/showdown_rank6/2026-11-29_01-00-00_opening_actions_and_reference_preservation.md']

if __name__=='__main__':
    checked=[]
    for p in FILES:
        text=p.read_text(encoding='utf-8')
        assert text.count('```')%2==0
        for target in re.findall(r'\]\(([^)]+)\)',text):
            if '://' in target or target.startswith('#'):continue
            path=(p.parent/target.split('#')[0]).resolve()
            assert path.is_file(),(p,target)
            checked.append(str(path.relative_to(ROOT)))
    receipt=json.loads((ROOT/'docs/data/progress_report_append_20261129.json').read_text())
    report=(ROOT/'progress_report.txt').read_bytes()
    assert hashlib.sha256(report[:receipt['original_bytes']]).hexdigest()==receipt['original_sha256']
    assert report.count(b'BEGIN CODEX RETROSPECTIVE - 29 NOVEMBER 2026')==1
    data=json.loads((ROOT/'docs/data/showdown55_retrospective_20261129.json').read_text())
    for row in data['benchmark']+data['latest']:
        assert row['ci'][0]<=row['win']<=row['ci'][1]
    print(json.dumps(dict(passed=True,links=len(checked),original_diary_bytes_preserved=receipt['original_bytes'],
                         figure_data_utc=data['utc'],report_words={p.name:len(p.read_text(encoding='utf-8').split()) for p in FILES})))
