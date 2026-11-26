"""Read-only compact snapshot for analysis; never loads policies or touches CUDA."""
import json
from pathlib import Path
from scripts.control_pbs_leaf_study import atomic,utc
ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT=LAB/'large_opening_20261125'

def read(p):return json.loads(p.read_text()) if p.exists() else {}
def records(p):
    return [[read(f) for f in sorted((p/'records').glob(f'p{s+1}_*.json'))] for s in (0,1)]

def main():
    result=dict(utc=utc(),status=read(OUT/'status.json'),queue=read(OUT/'queue.json'),
        worker=read(OUT/'worker.json'),manifest=read(OUT/'manifest.json'),
        checkpoint=read(OUT/'checkpoint.pt.json'),openings={},panels=[],references=[],events=[])
    for n in (4096,8192):
        result['openings'][str(n)]=read(OUT/f'opening_{n}/complete.json')
        for prefix in (0,1,2):
            folder=OUT/f'eval_{n}'/f'n{prefix}'
            result['panels'].append(dict(updates=n,prefix=prefix,records=records(folder),saved=read(folder/'result.json')))
    for name in ('c1_commit256k','c2_uniform4','c3_later64k','c4_uniform4_plus1m'):
        for prefix in (0,1,2):
            folder=LAB/'five_search_20261124'/name if prefix==0 else LAB/'minraise_d1_20261125'/name/f'n{prefix}'
            result['references'].append(dict(name=name.split('_')[0].upper(),prefix=prefix,records=records(folder)))
    result['opening_curve']=[json.loads(s) for s in (OUT/'opening_curve.jsonl').read_text().splitlines() if s.strip()]
    keep={'loading_resumable_checkpoint','saving_checkpoint','exporting_opening','opening_saved_and_verified',
          'build_complete','starting_worker','failed','worker_retry','panel_batch_complete'}
    with (OUT/'events.jsonl').open() as f:
        for line in f:
            try:r=json.loads(line)
            except ValueError:continue
            if r.get('stage') in keep:result['events'].append(r)
    atomic(OUT/'review_snapshot.json',result)
    print(json.dumps(dict(path=str(OUT/'review_snapshot.json'),bytes=(OUT/'review_snapshot.json').stat().st_size,
                         panels=[(p['updates'],p['prefix'],[len(rs) for rs in p['records']]) for p in result['panels']])))
if __name__=='__main__':main()
