"""Read saved replay metadata only; no training, network inference or solve."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch


def main(a):
    ck=torch.load(Path(a.source)/'checkpoint.pt',map_location='cpu',weights_only=False,mmap=True)
    d=ck['replay']['data'];last=d['last'];remaining=68-last
    if 'history_lo' not in d:raise ValueError('Replay did not retain public history')
    ply=torch.tensor([int(l).bit_count()+int(h).bit_count() for l,h in zip(d['history_lo'].tolist(),d['history_hi'].tolist())])
    result=dict(round=ck['active']['round'],rows=len(last),ordinary=[],query=[],note='Retained replay-position frequencies, not game visitation probabilities; total public ply counts both seats.')
    for name,source in (('ordinary',0),('query',1)):
        for lo,hi in ((0,0),(1,4),(5,8),(9,12),(13,68)):
            mask=(d['source']==source)&(ply>=lo)&(ply<=hi);n=int(mask.sum())
            if not n:continue
            r=remaining[mask].float()
            result[name].append(dict(ply=[lo,hi],rows=n,remaining_median=float(r.median()),
                fraction_complete_tail={str(k):float((r<=k).float().mean()) for k in (4,6,8,10,12,14,16)}))
    target=Path(a.out);target.write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);main(p.parse_args())
