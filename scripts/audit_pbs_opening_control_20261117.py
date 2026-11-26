"""Read-only pilot comparison; never changes the live scoring/allocation plan."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
import gc,io,json,sqlite3,sys,time,zlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs18_core import Tree
from scripts.pbs_opening_call_attack import OpeningCallAttack
from scripts.pbs_opening_control import prefix_call_value

ROOT=Path('artifacts/pbs_n006_precision_20261117')
OUT=Path('artifacts/pbs_opening_audit_20261117')


def read_decisions(seat):
    db=sqlite3.connect(f'file:{ROOT/f"queries_p{seat+1}.sqlite"}?mode=ro',uri=True)
    result={}
    for hid,data in db.execute('SELECT hid,data FROM block_arrays WHERE kind="decision"'):
        history=int(hid,16)
        if history.bit_count()>2:continue
        with np.load(io.BytesIO(zlib.decompress(data)),allow_pickle=False) as f:
            result[history]=tuple(f[k].copy() for k in sorted(f.files))
    db.close();return result


def stats(values):
    a=np.asarray(values,dtype=float)
    return dict(n=len(a),mean_percent=100*float(a.mean()),
                variance=float(a.var(ddof=1)) if len(a)>1 else None,
                se_pp=100*float(a.std(ddof=1)/np.sqrt(len(a))) if len(a)>1 else None)


def run():
    torch.set_num_threads(2);started=time.perf_counter()
    d,t,c=game55('cpu');tree=Tree(d,t,-1,0,depth=4,shared_calls=True)
    mean=np.load(ROOT/'opening/mean.npy',mmap_mode='r');report=[]
    for seat in (0,1):
        decisions=read_decisions(seat);fixed={h:item[0] for h,item in decisions.items()}
        engine=OpeningCallAttack(tree,mean,seat);result=engine.solve(fixed=fixed)
        known=result['defender_win_percent']/100
        alive=engine.surviving_prefix_mass()
        # Check every saved early D1 choice has the same value as its exact
        # horizon objective. P1's root choice has the shorter D1 horizon.
        if seat==1:
            short=OpeningCallAttack(tree,mean,seat);short.solve(True)
            choices=short.choices[0][0];root=fixed[0]
            q=short.q[0];regret=float((q.max(0).values-q[torch.as_tensor(root)-1,torch.arange(tree.h)]).sum())
        else:regret=None
        rows=[]
        for path in sorted((ROOT/'records').glob(f'pilot_p{seat+1}_*.json')):
            record=json.loads(path.read_text());state=torch.load(ROOT/'prefixes'/(path.stem+'.pt'),map_location='cpu',weights_only=False)
            z=prefix_call_value(state,t,seat);cv=np.asarray(record['controls']);early=np.asarray(state['controls'])
            y=record['score'];delta=y-z
            rows.append(dict(id=path.stem,done_at_prefix=state['done'],plies=record['plies'],z=z,
                score=y,controls=cv.tolist(),early_controls=early.tolist(),
                raw=y,hybrid=y+cv[0],reply=y+cv[1],opening_residual=known+delta,
                residual_hybrid=known+delta+cv[0]-early[0],residual_reply=known+delta+cv[1]-early[1]))
        metrics={name:stats([r[name] for r in rows]) for name in
            ('raw','hybrid','reply','opening_residual','residual_hybrid','residual_reply')}
        for name in ('opening_residual','residual_hybrid','residual_reply'):
            surviving=[known+alive*(r[name]-known) for r in rows if not r['done_at_prefix']]
            if surviving:metrics['conditional_'+name]=stats(surviving)
        # Independent pilot only: no confirmation outcomes or coefficients read.
        item=dict(seat=seat,known_opening_mean_percent=100*known,cached_early_decisions=len(fixed),
            surviving_prefix_probability=alive,cached_root_D1_objective_regret=regret,metrics=metrics,rows=rows)
        report.append(item)
        print(json.dumps({k:v for k,v in item.items() if k!='rows'}),flush=True)
        del engine;gc.collect()
    result=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),seats=report,
        seconds=time.perf_counter()-started,
        caveat='Read-only independent pilot. No control selection applied to running campaign. P1 partial pilot may be tiny.')
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'opening_control_pilot.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':run()
