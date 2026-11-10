"""Finite complete-collection check after the solver/initialisation pilot."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import gc, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_compact_runtime import SharedCompactValue, SharedCompactSearch, SharedMassTree
from scripts.pbs_two_action import TwoActionSearch, TwoActionEngine
from scripts.pbs_claim_order_collection import collect
from scripts.run_pbs30 import atomic_json, save
from scripts.run_pbs55_speed import inputs


def main():
    import fcntl
    out=Path('artifacts/pbs55_two_action_20261107'); source=Path('artifacts/pbs55_20261105/main')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert (source/'PAUSE').exists()
        summary=json.loads((out/'summary.json').read_text())
        def log(**kw):
            event=dict(**kw, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            print(json.dumps(event), flush=True)
            atomic_json(out/'summary.json', summary); atomic_json(out/'status.json', event)
            atomic_json(source/'two_action_experiment.json', dict(summary=summary, status=event))
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision('high'); d,t,c=game55('cuda')
        net=SharedCompactValue(d,t,c).to(d.device).eval()
        net.load_state_dict(torch.load('artifacts/pbs55_speed_20261107/compact616.pt',map_location='cpu',weights_only=True)['model'])
        # Verify full-size single-backup algebra at double precision independently
        # of the long float32 CFR trajectories used for speed measurements.
        if 'full_size_backup_check' not in summary:
            data=torch.load(source/'targets0059.pt',map_location='cpu',weights_only=True)
            dn,tn,cn=(v.double() for v in (d,t,c))
            exact=SharedCompactValue(dn,tn,cn).to(device=d.device,dtype=torch.float64).eval()
            exact.load_state_dict(net.state_dict()); rows=[]
            with torch.no_grad():
                for actor in (0,1):
                    tree=SharedMassTree(dn,tn,8,actor,depth=2); tree.uniform=tree.uniform.double()
                    eng=TwoActionEngine(tree,exact,2,graph=False)
                    x,y=inputs(data,8,actor,2,d.device); x,y=x.double(),y.double()
                    torch.manual_seed(570450+actor)
                    p=tree.normalize_strategy(torch.rand(2,tree.e,tree.h,device=d.device,dtype=torch.double))
                    eng.x.copy_(x); eng.y.copy_(y); p0,p1=eng.unpack(p); eng.p0.copy_(p0); eng.p1.copy_(p1)
                    q0,q1,v=eng.backup(); ref,q=tree.backup(p,tree.reaches(p,x,y),model=exact)
                    for s in (0,1):torch.testing.assert_close(v[s],ref[s][:,0],rtol=1e-10,atol=1e-14)
                    torch.testing.assert_close(q0[:,eng.root_cols],q[actor][:,eng.root_edges],rtol=1e-10,atol=1e-14)
                    torch.testing.assert_close(q1[:,eng.reply_i,eng.reply_j],q[1-actor][:,eng.reply_edges],rtol=1e-10,atol=1e-14)
                    rows.append(dict(actor=actor,max_root_error=max(float((v[s]-ref[s][:,0]).abs().max()) for s in (0,1))))
                    del tree,eng,p,p0,p1,q0,q1,v,ref,q
            summary['full_size_backup_check']=rows; del data,exact,dn,tn,cn; gc.collect();torch.cuda.empty_cache()
            log(kind='full_size_double_backup_passed',results=rows)
        summary.setdefault('collections',[])
        for label,cls in [('compact_generic',SharedCompactSearch),('compact_direct',TwoActionSearch)]:
            if any(r['method']==label for r in summary['collections']):continue
            torch.manual_seed(571280); search=cls(d,t,net,canonical_batch=8)
            log(kind='complete_collection_start',variant=label,episodes=128,updates=512)
            data,result=collect(search,128,512,lambda **kw:log(variant=label,**kw))
            save(out/(label+'_targets.pt'),data)
            summary['collections'].append(dict(method=label,**result))
            search.clear(); del data,search; gc.collect();torch.cuda.empty_cache()
            log(kind='complete_collection_result',variant=label,result=result)
        log(kind='finite_pilot_and_collection_complete_main_training_paused')


if __name__=='__main__':main()
