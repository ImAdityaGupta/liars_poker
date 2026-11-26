import pytest
import torch
from scripts.pbs18_core import game18
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_broad_avg import BroadAvgEngine, PersistentLeaf
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_gsg_search import GSGEngine, GSGTree, GSGSearch
from scripts.pbs_repair_search import RepairEngine, RepairSearch, LearnedRectLeaf, restrict_root


def fixture(device='cpu'):
    torch.set_num_threads(1);torch.manual_seed(20261120)
    d,t,c=game18(device);d,t,c=d.double(),t.double(),c.double()
    net=SeatValue(d,t,c,width=16).to(device).double().eval()
    with torch.no_grad():net.trunk[-1].weight.normal_(0,.015)
    x=torch.rand(1,len(d),device=device,dtype=d.dtype);y=torch.rand_like(x)
    x[:,0]=0;y[:,1]=0;x/=x.sum();y/=y.sum()
    return d,t,net,x,y


def test_protected_support_keeps_zero_prior_opponent_hands():
    d,t,net,x,y=fixture()
    for seat in (0,1):
        cd,ct,cx,cy,m=restrict_root(d,t,x,y,.01,'protect_opponent',seat)
        key='p2' if seat==0 else 'p1'
        assert torch.equal(m[key],torch.arange(len(d)))
    cd,ct,cx,cy,m=restrict_root(d,t,x,y,0,'full')
    assert cd.shape==d.shape and len(m['p1'])==len(m['p2'])==len(d)


@torch.no_grad()
@pytest.mark.parametrize('grouped',[False,True])
def test_neural_leaf_full_and_rectangular_parity(grouped):
    d,t,net,x,y=fixture();last=torch.tensor([8,12,14])
    for support in ('full','original'):
        _,_,xx,yy,m=restrict_root(d,t,x,y,.01,support)
        for actor in (0,1):
            got=LearnedRectLeaf(net,last,actor,m,chunk=2,grouped=grouped);got.setup_groups(t)
            ref=PersistentLeaf(net,last,actor,chunk=2)
            for fresh in (True,False,True):
                rx=xx.repeat(3,1)*torch.rand(3,1);ry=yy.repeat(3,1)*torch.rand(3,1)
                fx=torch.zeros(3,len(d),dtype=d.dtype);fy=torch.zeros_like(fx)
                fx[:,m['p1']]=rx;fy[:,m['p2']]=ry
                for seat in (0,1):
                    got.fresh=fresh;got.slot=seat
                    expected=ref(fx,fy,seat,fresh)[seat][:,m['p1' if seat==0 else 'p2']]
                    torch.testing.assert_close(got.value(rx,ry,seat),expected,atol=1e-12,rtol=1e-10)


@pytest.mark.parametrize('device',['cpu','cuda'])
@torch.no_grad()
def test_half_current_adapter_preserves_original(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('No CUDA')
    d,t,net,x,y=fixture(device);tr=GSGTree(t.shape[-1],12,0,device,4)
    result=[]
    for cls in (GSGEngine,RepairEngine):
        e=cls(tr,d,t,graph=device=='cuda');trace=[]
        e.stream(x,y,16,{i:None for i in (1,3,9,16)},
                 lambda it,z,p,b:trace.append(tuple(v.clone() for v in (*p,*b))))
        result.append(trace)
    for a,b in zip(*result):
        for aa,bb in zip(a,b):torch.testing.assert_close(aa,bb,atol=1e-12,rtol=1e-10)


@pytest.mark.parametrize('device',['cpu','cuda'])
@torch.no_grad()
def test_modified_average_matches_independent_broad_engine(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('No CUDA')
    d,t,net,x,y=fixture(device)
    for actor in (0,1):
        tr=GSGTree(t.shape[-1],10,actor,device,4)
        full=SharedMassTree(d,t,10,actor,depth=4,shared_calls=True)
        ref=BroadAvgEngine(full,net,1,refresh=4,graph=device=='cuda',chunk=4096,stable_numerics=True)
        expected=ref.run(x,y,12,trace=True,values=False)
        mapping=dict(p1=torch.arange(len(d),device=device),p2=torch.arange(len(d),device=device))
        e=RepairEngine(tr,d,t,net=net,mapping=mapping,full_truth=t,average_leaves=True,
                       refresh=4,graph=device=='cuda',leaf_chunk=4096)
        old={(full.masks[int(full.parent[i])],int(full.column[i])):i for i in range(full.e)}
        def check(it,z,p,b):
            for s in (0,1):
                edges=tr.seat_edges[s].cpu().tolist()
                ix=torch.tensor([old[(tr.masks[int(tr.parent[i])],int(tr.column[i]))] for i in edges],device=device)
                torch.testing.assert_close(p[s],expected['trace'][it-1,:,ix],atol=2e-10,rtol=1e-8)
                torch.testing.assert_close(b[s],expected['belief_trace'][it-1,:,ix],atol=2e-10,rtol=1e-8)
        e.stream(x,y,12,{i:None for i in range(1,13)},check)
        # This second run actually replays captured fresh/cached graphs between
        # observations; the traced run above exercises only eager callbacks.
        e.stream(x,y,12,{3:None,12:None},check)


@pytest.mark.parametrize('device',['cpu','cuda'])
@torch.no_grad()
def test_pinned_cpu_residual_cache_is_lossless(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('No CUDA')
    d,t,net,x,y=fixture(device);last=torch.tensor([8,12,14],device=device)
    mapping=dict(p1=torch.arange(len(d),device=device),p2=torch.arange(len(d),device=device))
    a=LearnedRectLeaf(net,last,0,mapping,chunk=2,cpu_cache=False);a.setup_groups(t)
    b=LearnedRectLeaf(net,last,0,mapping,chunk=2,cpu_cache=True);b.setup_groups(t)
    for fresh in (True,False,False,True,False):
        rx=x.repeat(3,1)*torch.rand(3,1,device=device);ry=y.repeat(3,1)*torch.rand(3,1,device=device)
        for seat in (0,1):
            a.fresh=b.fresh=fresh;a.slot=b.slot=seat
            torch.testing.assert_close(a.value(rx,ry,seat),b.value(rx,ry,seat),atol=0,rtol=0)


@pytest.mark.parametrize('device',['cpu','cuda'])
@torch.no_grad()
def test_solver_resume_preserves_both_half_steps_and_linear_average(device,deterministic_mode):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('No CUDA')
    d,t,net,x,y=fixture(device);tr=GSGTree(t.shape[-1],10,0,device,4)
    mapping=dict(p1=torch.arange(len(d),device=device),p2=torch.arange(len(d),device=device))
    def engine():return RepairEngine(tr,d,t,net=net,mapping=mapping,full_truth=t,average_leaves=True,
                                    refresh=4,graph=device=='cuda')
    full=engine();full.stream(x,y,16,{},lambda *v:None)
    partial=engine();partial.stream(x,y,8,{},lambda *v:None)
    saved=partial.checkpoint_state();del partial
    restored=engine();restored.stream(x,y,16,{},lambda *v:None,resume=saved)
    for name in ('p','reg','sums','phase1_sums','previous'):
        for got,want in zip(getattr(restored,name),getattr(full,name)):
            torch.testing.assert_close(got,want,atol=0,rtol=0)


@pytest.fixture
def deterministic_mode():
    previous=torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:yield
    finally:torch.use_deterministic_algorithms(previous)


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('learned',[False,True])
@torch.no_grad()
def test_sample_export_matches_original_without_final_unused_update(device,learned,deterministic_mode):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('No CUDA')
    d,t,net,x,y=fixture(device)
    search=RepairSearch(d,t,net=net if learned else None,average_leaves=learned,
                        updates=12,terminal_cutoff=2,passes=0,graph=device=='cuda')
    # Exercise fresh/cached refresh slots, different private draws and terminal
    # blocks. Comparison is to the original complete-last-update path.
    for last,draw in ((10,1),(10,2),(10,5),(10,8),(16,5)):
        old=GSGSearch.sampled_block(search,last,0,x,y,12,draw)
        new=search.sampled_block(last,0,x,y,12,draw)
        assert old['tree'].masks==new['tree'].masks
        for name in ('policy','belief'):
            for expected,actual in zip(old[name],new[name]):
                torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        for key in ('p1','p2','discarded_mass'):
            torch.testing.assert_close(new['mapping'][key],old['mapping'][key],atol=0,rtol=0)


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('last',[-1,7])
@torch.no_grad()
def test_memory_bounded_frontier_scores_preserve_selection(device,last,deterministic_mode):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('No CUDA')
    d,t,net,x,y=fixture(device);tr=GSGTree(t.shape[-1],last,0,device,4)
    mapping=dict(p1=torch.arange(len(d),device=device),p2=torch.arange(len(d),device=device))
    e=RepairEngine(tr,d,t,net=net,mapping=mapping,full_truth=t,average_leaves=True,graph=device=='cuda' and last>=0)
    e.stream(x,y,16,{},lambda *v:None)
    e.correcting=False;e.fresh=True
    expected=GSGEngine.frontier_scores(e,True)
    e.correcting=True
    state=lambda:e.p+e.reg+e.sums+e.phase1_sums+e.previous+[e.counter]
    stored=[v.clone() for v in state()]
    actual=e.frontier_scores(True)
    for got,want in zip(actual,expected):torch.testing.assert_close(got,want,atol=0,rtol=0)
    for got,want in zip(state(),stored):torch.testing.assert_close(got,want,atol=0,rtol=0)
    assert e.correcting
    assert not e.graphs and e.graph is None


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@torch.no_grad()
def test_bounded_memory_engine_keeps_gpu_policy_and_beliefs_identical(dtype,deterministic_mode):
    if not torch.cuda.is_available():pytest.skip('No CUDA')
    d,t,net,x,y=fixture('cuda');d,t,x,y=[z.to(dtype) for z in (d,t,x,y)];net=net.to(dtype)
    tr=GSGTree(t.shape[-1],10,0,'cuda',4)
    mapping=dict(p1=torch.arange(len(d),device=d.device),p2=torch.arange(len(d),device=d.device))
    outputs=[]
    for graph,cpu_cache in ((True,False),(False,True)):
        e=RepairEngine(tr,d,t,net=net,mapping=mapping,full_truth=t,average_leaves=True,
                       refresh=4,graph=graph,cpu_cache=cpu_cache)
        collected=[]
        e.stream(x,y,16,{3:None,8:None,16:None},lambda it,unused,p,b:collected.append(
            tuple(z.clone() for z in (*p,*b))))
        outputs.append(collected);e.close()
    for old,new in zip(*outputs):
        for a,b in zip(old,new):torch.testing.assert_close(a,b,atol=0,rtol=0)


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('batch',[1,3])
@torch.no_grad()
def test_streamed_frontier_gather_matches_materialized_inputs(device,batch):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('No CUDA')
    d,t,net,x,y=fixture(device)
    # Irregular node indices, more than one batch, rectangular hand indexing,
    # both alternating slots, and cached/fresh inference must all match.
    ids=dict(p1=torch.arange(0,len(d),2,device=device),p2=torch.arange(1,len(d),2,device=device))
    boundary=torch.tensor([2,5,6],device=device)
    last=torch.tensor([8,12,14],device=device).repeat(batch)
    direct=LearnedRectLeaf(net,last,1,ids,chunk=2);direct.setup_groups(t)
    streamed=LearnedRectLeaf(net,last,1,ids,chunk=2);streamed.setup_groups(t)
    for fresh in (True,False,True):
        rx=torch.rand(batch,8,len(ids['p1']),device=device,dtype=d.dtype)
        ry=torch.rand(batch,8,len(ids['p2']),device=device,dtype=d.dtype)
        for seat in (0,1):
            direct.slot=streamed.slot=seat;direct.fresh=streamed.fresh=fresh
            expected=direct.value(rx[:,boundary].flatten(0,1),ry[:,boundary].flatten(0,1),seat)
            actual=streamed.grouped_value(rx,ry,seat,boundary=boundary)
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@torch.no_grad()
def test_bounded_backup_keeps_complete_parent_reductions_exact(device,dtype,deterministic_mode):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('No CUDA')
    d,t,net,x,y=fixture(device);d,t,x,y=[z.to(dtype) for z in (d,t,x,y)]
    # Deliberately tiny chunks cross many parent boundaries. Uneven depth
    # checks that BR max backups leave unexpanded boundary values intact.
    tr=GSGTree(t.shape[-1],4,0,device,4,[(1<<0)|(1<<1)|(1<<2)|(1<<3)])
    e=RepairEngine(tr,d,t,graph=False,backup_chunk_rows=5)
    e.reset(x,y)
    for s in (0,1):e.p[s].copy_(tr.normalize(torch.rand_like(e.p[s]),s))
    reaches=tr.reaches(e.p,x,y)
    for a,b in zip(e.reaches(e.p,x,y),reaches):torch.testing.assert_close(a,b,atol=0,rtol=0)
    for br in (False,True):
        for seat in (0,1):
            leaves=d.new_empty(1,len(tr.boundary),len(d)).uniform_(-1,1)
            expected=GSGEngine.backup(e,e.p,reaches,seat,leaves,best_response=br)
            got=e.backup(e.p,reaches,seat,leaves,best_response=br)
            for a,b in zip(got,expected):torch.testing.assert_close(a,b,atol=0,rtol=0)
