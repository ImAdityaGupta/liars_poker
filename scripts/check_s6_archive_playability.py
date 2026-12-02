"""Bounded CPU policy checks on retained archives and the isolated saved update."""
import argparse,json,time
from pathlib import Path
import torch
from scripts.pbs_checkpoint_policy import CheckpointOpening

def check(path,update):
    start=time.time();p=CheckpointOpening.load(path,cached_chunks=2)
    assert p.metrics['updates']==update
    queries=[]
    histories=[0,1,3,7,15,31]+[sum(1<<c for c in range(s,s+n)) for s in (12,40,55) for n in (1,2,3,4,5)]
    if p.children:
        selected=next(int(h) for h in p.children if int(h).bit_length()<p.k-1)
        histories.extend([selected,selected|(1<<selected.bit_length())])
    for h in histories:
        if not p.covers(h):continue
        rows=p.rows(h);assert torch.isfinite(rows).all() and (rows>=0).all()
        torch.testing.assert_close(rows.sum(1),torch.ones(len(rows)),atol=2e-6,rtol=2e-6)
        queries.append(dict(history=h,ply=h.bit_count()))
    for seat in (0,1):
        h=sum(1<<c for c in range(60,65+seat))
        summary=p.summary(h,seat,'cpu');assert torch.isfinite(summary.opponent_value).all()
    assert not torch.cuda.is_initialized()
    return dict(path=str(path),metrics=p.metrics,queries=queries,handoff_seats=[0,1],seconds=time.time()-start)

def main():
    a=argparse.ArgumentParser();a.add_argument('archive',type=Path);a.add_argument('work',type=Path);a.add_argument('--archive-only',action='store_true');p=a.parse_args()
    torch.set_num_threads(2)
    rows=[check(p.archive/'six2580',2580),check(p.archive/'six4685/checkpoint',4685)]
    assert rows[1]['metrics']['average_updates']==2423 and rows[1]['metrics']['average_start']==2262
    if not p.archive_only:
        info=json.loads((p.work/'restore.json').read_text());prod=Path(info['production'])
        rows.append(check(prod,4686))
        assert rows[2]['metrics']['average_updates']==2424 and rows[2]['metrics']['average_start']==2262
    result=dict(passed=True,policies=rows,utc=time.time())
    (p.work/'policy_verified.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
