"""Final bounded occupancy/precision checks; no training against the hybrid."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_compact_runtime import SharedCompactValue
from scripts.pbs55_mixed_collection import BatchedSearch,collect
from scripts.pbs55_weighted_learning import hand_weights
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.run_pbs30 import atomic_json


def main():
    import fcntl
    out=Path('artifacts/pbs55_learning_20261107')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        torch.set_num_threads(1);torch.manual_seed(570731)
        torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
        d,t,c=game55('cuda');net=SharedCompactValue(d,t,c).to(d.device).eval()
        net.load_state_dict(torch.load('artifacts/pbs55_speed_20261107/compact616.pt',map_location='cpu',weights_only=True)['model'])
        def log(**kw):
            event=dict(**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            print(json.dumps(event),flush=True);atomic_json(out/'pilot_status.json',event)
        search=BatchedSearch(d,t,net,adaptive=True)
        data,col=collect(search,256,1024,log,strong_updates=2048);search.clear()
        previous=json.loads((out/'pilot_summary.json').read_text())['collections'][0]
        report=dict(occupancy_collection=col,previous_collection=previous,
            elapsed_speedup=previous['seconds']/col['seconds'],
            throughput_speedup=(col['targets']/col['seconds'])/(previous['targets']/previous['seconds']))
        log(kind='occupancy_complete',report=report)
        state=torch.load(out/'pilot_resume.pt',map_location='cpu',weights_only=False)
        net.load_state_dict(state['model']);replay=state['replay'];audit=[]
        with torch.no_grad():
            for item in replay[-2:]:
                z={k:v.to(d.device) for k,v in item.items()}
                v=net(z['last'],z['x'],z['y'],z['actor']);w=hand_weights(d,z['x'],z['y'],floor=0.)
                audit.append(dict(rows=len(z['last']),prediction_outside_probability=sum(float(((v[s].abs()>1)*w[s]).sum(1).mean()) for s in (0,1))/2,
                    target_outside_probability=sum(float(((z[f'v{s}'].abs()>1.0001)*w[s]).sum(1).mean()) for s in (0,1))/2,
                    max_abs_prediction=max(float(p.abs().max()) for p in v)))
        report['range_audit']=audit;del state,replay,data;gc.collect();torch.cuda.empty_cache()
        coefficients=torch.load('artifacts/pbs55_20261105/main/checkpoint.pt',map_location='cpu',weights_only=False)['calibration']['coefficients']
        opponent=Opponent55();results=[]
        # Small fixed-count diagnostic. Nothing here selects the training loss.
        for updates in (1024,2048):
            fixed=BatchedSearch(d,t,net)
            result=evaluate_claim_order(fixed,opponent,128,log,updates=updates,seed=5717001,coefficients=coefficients)
            atomic_json(out/f'gate_eval_{updates}.json',result)
            results.append(dict(updates=updates,seats=result['seats'],seconds=result['seconds']))
            fixed.clear();del fixed;gc.collect();torch.cuda.empty_cache()
        report['evaluations']=results;report['passed']=all(all(s['win_percent']>30 for s in r['seats']) for r in results)
        atomic_json(out/'final_gate.json',report);log(kind='final_gate_complete',report=report)


if __name__=='__main__':main()
