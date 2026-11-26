import torch
from scripts.pbs_sog_batched_teachers import mixed_teacher_batches
from scripts.pbs_sog_explicit_choice import ExplicitChoiceSearch
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.run_pbs_sog import history_for


@torch.no_grad()
def test_batched_teacher_rows_match_terminal_independent_targets():
    torch.manual_seed(123);d=torch.rand(2,2,dtype=torch.float64);d=(d+d.T)/2;d/=d.sum()
    t=torch.randint(2,(2,2,5)).to(d);t=torch.maximum(t,t.transpose(0,1))
    net=ChoiceMatrixValue(d,t);net.prepare();rows=[]
    for i,last in enumerate([1,2,3,1,4]):
        x=torch.rand(2,dtype=d.dtype);x/=x.sum();y=torch.rand_like(x);y/=y.sum()
        rows.append(dict(last=last,actor=0,x=x,y=y,key=str(i)))
    out=[r for batch,_ in mixed_teacher_batches(d,t,net,rows,updates=64,batch=2,span=8,extra_edges=0,graph=False) for r in batch]
    assert {r['key'] for r in out}=={r['key'] for r in rows}
    for r in out:
        q=ExplicitChoiceSearch(d,t,net,updates=64,extra_edges=0,graph=False).solve(history_for(r['last'],0),r['x'][None],r['y'][None])
        for seat,mass in enumerate((r['y'][None]@d.T,r['x'][None]@d)):
            torch.testing.assert_close(r[f'v{seat}'],q.values[seat][0,0]/mass[0],rtol=1e-8,atol=1e-10)


@torch.no_grad()
def test_adaptive_teacher_records_real_budget_and_respects_cap():
    torch.set_num_threads(1);torch.manual_seed(81)
    d=torch.rand(3,3,dtype=torch.float64);d=(d+d.T)/2;d/=d.sum()
    t=torch.randint(2,(3,3,5)).to(d);t=torch.maximum(t,t.transpose(0,1))
    net=ChoiceMatrixValue(d,t);net.prepare();x=torch.ones(3,dtype=d.dtype)/3
    rows=[dict(last=1,actor=0,x=x,y=x,key='a'),dict(last=2,actor=0,x=x,y=x,key='b')]
    groups=list(mixed_teacher_batches(d,t,net,rows,updates=8,batch=2,span=8,extra_edges=0,
                                      graph=False,gap_target=.001,max_updates=64))
    for rr,details in groups:
        assert details['updates'] in (8,16,32,64)
        assert details['updates']==64 or details['max_local_gap']<=.001
        assert all(r['teacher_updates']==details['updates'] for r in rr)
