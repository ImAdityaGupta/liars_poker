"""Bounded batch audit; suspend production and always resume it afterward."""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import json,signal,sys,time
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.profile_cfr69_two_reply import descendants

root=Path('artifacts/cfr69_two_reply_attack_20261026')
state=json.loads((root/'status.json').read_text());pid=int(state['pid'])
assert state['status']=='running' and state['stage']=='build'
assert b'run_cfr69_two_reply_queue.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
stopped=[];start=time.time()
try:
    os.kill(pid,signal.SIGSTOP);stopped.append(pid)
    for p in descendants(pid)[1:]:
        try:os.kill(p,signal.SIGSTOP);stopped.append(p)
        except ProcessLookupError:pass
    import numpy as np
    import torch
    from scripts.cfr69_two_reply_attack import RootEvaluator
    torch.set_num_threads(1)
    ev=RootEvaluator(root,'M10');ev.exact_pruning=True
    ev.evaluate(18000)  # Warm lazy native/CUDA setup before timing.
    batches=Counter()
    def hook(model,args):batches[int(args[0].shape[0])]+=1
    handles=[ev.policy._model(i).register_forward_pre_hook(hook) for i in (0,1)]
    baseline={};out=[]
    indices=[int(np.flatnonzero((ev.triples==t).all(1))[0]) for t in ((7,8,20),(7,15,43))]
    # Isolate each batching layer, including substantially larger settings.
    for action,group,fetch in [(4,32,512),(4,128,512),(4,512,2048),(16,128,1024),(32,128,1024),(4,32,512)]:
        ev.action_batch=action;ev.e.responder_history_batch_size=group;ev.br.max_batch_histories=fetch
        for idx in indices:
            batches.clear();r=ev.evaluate(idx)
            if idx not in baseline:baseline[idx]=r
            ref=baseline[idx]
            row=dict(index=idx,history=ev.triples[idx].tolist(),action_batch=action,
                responder_batch=group,fetch_batch=fetch,seconds=r['seconds'],
                network_calls=sum(batches.values()),network_rows=sum(k*v for k,v in batches.items()),
                batch_histogram=dict(sorted(batches.items())),
                best_action_changes=int((r['best']!=ref['best']).sum()),
                d1_action_changes=int((r['d1']!=ref['d1']).sum()),
                max_value_difference=float(max(np.abs(r[k]-ref[k]).max() for k in ('best_value','d1_value'))))
            out.append(row)
            print(json.dumps(row),flush=True)
            (root/'batch_audit.json').write_text(json.dumps(out,indent=2))
finally:
    for p in reversed(stopped):
        try:os.kill(p,signal.SIGCONT)
        except ProcessLookupError:pass
    print(json.dumps(dict(resumed=True,pause_seconds=time.time()-start)),flush=True)
