"""Summarize compact saved diagnostics; does not access models or the GPU."""
import argparse
import json
from pathlib import Path


def main(root):
    root=Path(root)
    timing=[]
    quality=[]
    for path in root.rglob('terminal_results.json'):
        data=json.loads(path.read_text())
        timing.extend(data.get('records',[]))
        quality.extend(data.get('quality',[]))
    for remaining in sorted({r['remaining'] for r in timing}):
        rows=[r for r in timing if r['remaining']==remaining and 'projected_512_seconds_per_root' in r]
        if not rows:continue
        best=min(rows,key=lambda r:r['projected_512_seconds_per_root'])
        one=next((r for r in rows if r['batch']==1),None)
        q=[r for r in quality if r['remaining']==remaining and r['updates']==512]
        gaps=[x for r in q for x in r['gap_percent']]
        print(json.dumps(dict(kind='terminal',remaining=remaining,batch=best['batch'],
            seconds_per_root=best['projected_512_seconds_per_root'],
            single_seconds=None if one is None else one['projected_512_seconds_per_root'],
            peak_gib=best['peak_gib'],matched=best['matched_last'],
            gap_range=None if not gaps else [min(gaps),max(gaps)])))
    for path in sorted(root.rglob('numerical_results.json')):
        data=json.loads(path.read_text());rows=data['records']
        for dtype in ('torch.float64','torch.float32'):
            for kind in ('implementation','batch','graph','reset'):
                group=[r for r in rows if r.get('dtype')==dtype and r['kind']==kind]
                if not group:continue
                worst=max(group,key=lambda r:r['value_rmse'])
                print(json.dumps(dict(path=str(path),dtype=dtype,kind=kind,count=len(group),
                    max_value=max(r['value_max'] for r in group),max_rmse=worst['value_rmse'],
                    worst_last=worst['last'],worst_actor=worst['actor'],
                    max_policy=max(r['root_policy_max'] for r in group))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');main(p.parse_args().root)
