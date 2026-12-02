"""CPU check of the actual checkpoint adapter at its first two plies."""
import json,time
import torch
from scripts.pbs_six_frontier_study import OUT,opening,atomic
from scripts.pbs_exact_fixed import FixedRows,FixedOpening

def main():
    o=opening();start=time.perf_counter();workers=[];results=[]
    for seat in (0,1):
        worker=FixedOpening(FixedRows([o,o],'cpu'),o.d,o.truth,seat,batch=16)
        results.append(worker.integrate(max_ply=2));workers.append(worker)
    assert abs(sum(r['win_contribution'] for r in results)-results[0]['terminal_mass'])<2e-9
    assert len(workers[0].frontier)==len(workers[1].frontier)
    for a,b in zip(workers[0].frontier,workers[1].frontier):
        assert a.history==b.history and a.mass==b.mass
        torch.testing.assert_close(a.x,b.x,rtol=0,atol=0);torch.testing.assert_close(a.y,b.y,rtol=0,atol=0)
    report=dict(passed=True,seconds=time.perf_counter()-start,results=results,
        check='Identical actual policies have complementary terminal scores and identical retained PBSs')
    atomic(OUT/'fixed_prefix_check.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
