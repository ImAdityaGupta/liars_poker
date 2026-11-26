"""Short layer-update audit, temporarily suspending the named finite evaluator."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,signal,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_call_depth import CallTree,CallDepthEngine,LayerCallDepthEngine
from scripts.run_pbs30 import atomic_json


def main(a):
    out=Path('artifacts/pbs_call_depth_probe_20261115');start=time.perf_counter();paused=False
    try:
        if a.pause_pid:
            command=Path(f'/proc/{a.pause_pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
            assert 'run_pbs_call_depth_eval.py' in command and 'pbs_call_depth_eval_20261115' in command
            os.kill(a.pause_pid,signal.SIGSTOP);paused=True
            # Already queued GPU kernels must finish before timing another process.
            for _ in range(60):
                util=int(subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True).strip())
                if util<5:break
                time.sleep(1)
            else:raise RuntimeError('Paused evaluator still has outstanding GPU work')
        torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True);torch.manual_seed(151104)
        d,t,c=game55('cuda');root=d.new_full((1,len(d)),1/len(d));results=dict(parity=[],timings=[])
        with torch.no_grad():
            for actor in (0,1):
                tree=CallTree(d,t,44,actor,4);x=torch.rand(4,len(d),device=d.device);y=torch.rand_like(x)
                x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True);x[0].zero_();x[0,17]=1
                draws=torch.tensor([1,11,45,128],device=d.device)
                ref=CallDepthEngine(tree,4);fast=LayerCallDepthEngine(tree,4)
                expected=ref.run(x,y,128,draws);got=fast.run(x,y,128,draws)
                errors={k:float((got[k]-expected[k]).abs().max()) for k in expected}
                print(json.dumps(dict(kind='parity',actor=actor,errors=errors)),flush=True)
                for k in expected:torch.testing.assert_close(got[k],expected[k],atol=1e-5,rtol=1e-5)
                results['parity'].append(dict(actor=actor,errors=errors))
                del tree,ref,fast,expected,got,x,y;gc.collect();torch.cuda.empty_cache()
            for last,batch in [(-1,1),(28,4),(56,64)]:
                tree=CallTree(d,t,last,0,4);x=root.expand(batch,-1).clone();times={}
                for name,cls in [('full',CallDepthEngine),('layers',LayerCallDepthEngine)]:
                    engine=cls(tree,batch);engine.prepare(x,x);torch.cuda.synchronize();tick=time.perf_counter()
                    engine.run(x,x,48,draws=torch.full((batch,),48,device=d.device));torch.cuda.synchronize()
                    times[name]=(time.perf_counter()-tick)/48
                    del engine;gc.collect();torch.cuda.empty_cache()
                row=dict(last=last,batch=batch,seconds_per_update=times,speedup=times['full']/times['layers'])
                results['timings'].append(row);print(json.dumps(row),flush=True)
                del tree,x;gc.collect();torch.cuda.empty_cache()
            atomic_json(out/'layer_results.json',results)
    except Exception:
        atomic_json(out/'layer_failed.json',dict(error=traceback.format_exc()));raise
    finally:
        elapsed=time.perf_counter()-start
        if paused:
            os.kill(a.pause_pid,signal.SIGCONT)
            atomic_json(out/'evaluation_pause.json',dict(pid=a.pause_pid,seconds=elapsed,resumed=True))
            print(json.dumps(dict(kind='evaluator_resumed',pid=a.pause_pid,pause_seconds=elapsed)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pause-pid',type=int,default=0);main(p.parse_args())
