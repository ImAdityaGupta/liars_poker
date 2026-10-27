"""Bounded GPU profile with automatic suspension/resumption of the build tree."""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import argparse,json,signal,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def descendants(parent):
    children={}
    for p in Path('/proc').glob('[0-9]*/status'):
        try:
            ppid=int(next(x.split()[1] for x in p.read_text().splitlines() if x.startswith('PPid:')))
            children.setdefault(ppid,[]).append(int(p.parent.name))
        except (OSError,StopIteration):pass
    result=[]; todo=[parent]
    while todo:
        pid=todo.pop();result.append(pid);todo.extend(children.get(pid,[]))
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--indices',default='0,100,15000,18000');ap.add_argument('--optimized',action='store_true');ap.add_argument('--check-targets',action='store_true');a=ap.parse_args()
    root=Path('artifacts/cfr69_two_reply_attack_20261026')
    state=json.loads((root/'status.json').read_text());pid=int(state['pid'])
    assert state['stage']=='build' and state['status']=='running'
    assert b'run_cfr69_two_reply_queue.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
    stopped=[];started=time.time()
    try:
        os.kill(pid,signal.SIGSTOP);stopped.append(pid)
        for p in descendants(pid)[1:]:
            try:os.kill(p,signal.SIGSTOP);stopped.append(p)
            except ProcessLookupError:pass
        import numpy as np
        import torch
        from scripts.cfr69_two_reply_attack import RootEvaluator
        torch.set_num_threads(1)
        if a.check_targets:
            from scripts.cfr69_neural_suffix_policy import SuffixBR
            checks=[]
            for target in ('M10','B','S'):
                ev=RootEvaluator(root,target)
                for idx in (100,15000,18000,52393):
                    ev.exact_pruning=False;ev.br.__class__=SuffixBR
                    b=ev.evaluate(idx)
                    ev.exact_pruning=True;r=ev.evaluate(idx)
                    np.testing.assert_array_equal(r['best'],b['best'])
                    np.testing.assert_array_equal(r['d1'],b['d1'])
                    mask=np.isfinite(r['q'])
                    np.testing.assert_allclose(r['q'][mask],b['q'][mask],atol=3e-6,rtol=0)
                    for key in ('best_value','d1_value'):
                        np.testing.assert_allclose(r[key],b[key],atol=3e-6,rtol=0)
                    checks.append(dict(target=target,index=idx,baseline=b['seconds'],optimized=r['seconds'],
                        max_value_error=float(np.abs(r['best_value']-b['best_value']).max()),
                        same_actions=True,rollout_hands=r['rollout_hands'],active_hands=r['active_hands']))
                    print(json.dumps(checks[-1]),flush=True)
                del ev
            (root/'shortcut_checks.json').write_text(json.dumps(checks,indent=2))
            sys.exit(0)
        ev=RootEvaluator(root,'M10');ev.exact_pruning=a.optimized
        metrics=['network_query_s','network_rows','choice_score_s','shortcut_calls','shortcut_requested']
        for idx in map(int,a.indices.split(',')):
            before={k:getattr(ev.br,k,0) for k in metrics}
            r=ev.evaluate(idx)
            data=dict(index=idx,history=ev.triples[idx].tolist(),seconds=r['seconds'],
                metrics={k:getattr(ev.br,k,0)-before[k] for k in metrics},active_hands=r['active_hands'],
                rollout_hands=r.get('rollout_hands'),optimized=a.optimized)
            path=root/'profile';path.mkdir(exist_ok=True)
            name=f'{idx}_{"optimized" if a.optimized else "baseline"}'
            np.savez(path/(name+'.npz'),**r)
            if a.optimized:
                baseline=path/f'{idx}_baseline.npz'
                if baseline.exists():
                    with np.load(baseline) as b:
                        data['best_action_changes']=int((r['best']!=b['best']).sum())
                        data['d1_action_changes']=int((r['d1']!=b['d1']).sum())
                        data['max_best_value_error']=float(np.abs(r['best_value']-b['best_value']).max())
                        data['max_d1_value_error']=float(np.abs(r['d1_value']-b['d1_value']).max())
                        assert data['best_action_changes']==data['d1_action_changes']==0,data
                        np.testing.assert_allclose(r['best_value'],b['best_value'],atol=3e-6,rtol=0)
                        np.testing.assert_allclose(r['d1_value'],b['d1_value'],atol=3e-6,rtol=0)
            (path/(name+'.json')).write_text(json.dumps(data,indent=2))
            print(json.dumps(data),flush=True)
    finally:
        for p in reversed(stopped):
            try:os.kill(p,signal.SIGCONT)
            except ProcessLookupError:pass
        print(json.dumps(dict(resumed=stopped,pause_seconds=time.time()-started)),flush=True)
