"""Read existing CFR opening marginals; no policy reconstruction or GPU use."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
result={}
for name in ('projected4k','projected64k','projected256k','full4_probe'):
    path=LAB/'opening_idea_study_20261122'/name/'opening_curve.jsonl'
    rows=[]
    if path.exists():
        for line in path.read_text().splitlines():
            r=json.loads(line);p=r['opening_probabilities']
            rows.append(dict(updates=r['target_updates'],edges=r['edges'],
                high_card=100*sum(p[1:7]),pair=100*sum(p[7:13]),other=100*sum(p[13:]),
                six_high=100*p[6]))
    result[name]=rows
out=LAB/'five_search_20261124/saved_historical_opening_curves.json'
out.write_text(json.dumps(result,indent=2));print(json.dumps(result))
