"""Summarize saved metadata only; no VM operations or artifact changes."""
from collections import defaultdict
import gzip,json,re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/six_retirement_plan_20261201'


def rows(instance):
    path=OUT/str(instance)/'files.jsonl.gz'
    if path.exists():
        with gzip.open(path,'rt') as f:return [json.loads(line) for line in f]
    path=OUT/str(instance)/'files.txt'
    result=[];folder=None
    for line in path.read_text().splitlines():
        if line.endswith(':') and '/root/liars_poker/artifacts' in line:
            folder=line.split('/root/liars_poker/',1)[1][:-1]
        elif folder and line.startswith('-'):
            bits=line.split(maxsplit=8)
            if len(bits)==9:result.append(dict(path=folder+'/'+bits[8],bytes=int(bits[4])))
    return result


def main():
    report={}
    for instance in (61054688,63261329,63415361):
        items=rows(instance);groups=defaultdict(int)
        for item in items:groups['/'.join(item['path'].split('/')[:3])]+=item['bytes']
        report[instance]=dict(files=len(items),groups=dict(sorted(groups.items(),key=lambda kv:-kv[1])),
            large_files=sorted(items,key=lambda r:-r['bytes'])[:25])
        print(instance,len(items))
        for key,size in list(report[instance]['groups'].items())[:18]:print(f'{size/2**30:8.3f} GiB {key}')
    (OUT/'file_summary.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
