"""Compact status/results for the second uniform-six speed investigation."""
import json
from scripts.pbs_six_common import OUT,atomic


def main():
    result={}
    for path in sorted(OUT.glob('pipeline_*')):
        if path.is_dir():
            p=path/'timing.json'
            if p.exists():
                rows=json.loads(p.read_text()).get('rows',[])
                result[path.name]=dict(updates=len(rows),last=rows[-3:],complete=(path/'complete.json').exists())
            elif (path/'training.jsonl').exists():
                rows=[json.loads(line) for line in (path/'training.jsonl').read_text().splitlines()]
                result[path.name]=dict(updates=len(rows),seconds=[r['seconds_per_update'] for r in rows],
                    complete=(path/'training_complete.json').exists())
    for name in ('selected_reaches_parity','child_pages_parity','child_graph_parity','resident_average_parity',
                 'pipeline_growth_recovery','pipeline_async_growth_recovery'):
        p=OUT/f'{name}.json'
        if p.exists():result[name]=json.loads(p.read_text())
    for path in sorted(OUT.glob('grown_batch_profile_raw_bucketed_bulk_parentfence_faststorage_paths*rawlimit1073741824.json')):
        r=json.loads(path.read_text())
        result[path.stem]={k:r[k] for k in ('seconds','state_gib','gpu_allocated_gib','page_hits','page_fallbacks','page_rebuilds') if k in r}
    prod=json.loads((OUT/'production_uniform6_10m_v1'/'status.json').read_text())
    result['production']={k:v for k,v in prod.items() if k not in ('average','current')}
    atomic(OUT/'pipeline_speed_receipt.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
