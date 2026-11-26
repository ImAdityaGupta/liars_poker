import numpy as np
import json
import sys
import pytest
import torch
from scripts.pbs_block_response_service import OpeningBank, BlockPopulation, BlockD1
from scripts.pbs_block_d1_eval import trajectory
from scripts.pbs_d1_precision import walk, save_bank, load_bank, reply_control, choose_coefficients, sample_plan, summarize
from scripts.pbs_match_controls import action_correction
from scripts.pbs30_range_eval import action_marginal
from tests.test_pbs_block_response_service import small_search


@pytest.mark.skipif(sys.platform=='win32',reason='Production coordinator uses Linux process locks')
def test_first_production_record_creates_missing_directory(tmp_path,monkeypatch):
    from scripts import run_pbs_d1_precision as runner
    monkeypatch.setattr(runner,'OUT',tmp_path/'fresh_campaign')
    job=dict(id='pilot_p2_00000')
    path=runner.result_path(job)
    runner.atomic_json(path,dict(score=.5,controls=[0.,0.],**job))
    assert json.loads(path.read_text())['score']==.5
    assert not path.with_suffix('.tmp').exists()


@pytest.fixture(params=['cpu','cuda'])
def search(request):
    if request.param=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable locally')
    s=small_search()
    if request.param=='cuda':
        s=type(s)(s.d.cuda(),s.t.cuda(),s.net.cuda(),terminal_cutoff=1,opening_updates=5)
    return s


def attacker(s,bank,seat):
    return BlockD1(BlockPopulation(s,seat,5,3,seed=6103,opening_bank=bank))


def test_opening_bank_verified_roundtrip(search,tmp_path):
    s=search;bank=OpeningBank.build(s,5,torch.tensor([1,3,5]))
    save_bank(tmp_path,bank,dict(policy='test'));loaded=load_bank(tmp_path,dict(policy='test'))
    for name in ('mean','sampled','belief','draws'):
        torch.testing.assert_close(getattr(loaded,name),getattr(bank,name),atol=0,rtol=0)
    with pytest.raises(ValueError,match='fingerprint'):load_bank(tmp_path,dict(policy='changed'))
    for seat,hist in ((0,7),(1,0)):
        a=attacker(s,bank,seat);b=attacker(s,loaded,seat)
        np.testing.assert_array_equal(a.choices([hist]),b.choices([hist]))
    with (tmp_path/'draws.npy').open('r+b') as f:f.seek(-1,2);f.write(b'\xff')
    with pytest.raises(ValueError,match='checksum'):load_bank(tmp_path,dict(policy='test'))


def test_stream_prefix_resume_matches_original_scorer(search):
    s=search;T=5;draws=torch.tensor([1,3,5,2,4])
    full=OpeningBank.build(s,T,draws)
    bank=OpeningBank(full.mean,full.sampled[:3],full.belief[:3],draws[:3],T)
    original=[];prefixes=[]
    for seat in (0,1):
        a=attacker(s,bank,seat)
        r=trajectory(s,a,seat,full.sampled[3+seat],full.belief[3+seat],16300+seat)
        original.append(r)
    attacks=[attacker(s,bank,seat) for seat in (0,1)]
    before=[a.population.observations for a in attacks]
    def callback(ids,p,b):
        for seat in ids.tolist():
            prefixes.append((seat,walk(s,attacks[seat],seat,16300+seat,
                opening_policy=p[0],opening_belief=b[0],prefix_only=True)))
            assert [a.population.observations for a in attacks]==before
    s.stream_opening(draws[3:].to(s.d.device),T,callback,values=False)
    for seat,state in prefixes:
        result=walk(s,attacks[seat],seat,16300+seat,state=state)
        assert result['score']==pytest.approx(original[seat]['score'],abs=2e-7)
        assert result['plies']==original[seat]['plies']
        assert result['new_solves']==original[seat]['new_solves']
        assert np.isfinite(result['controls']).all()


def test_reply_control_has_exact_zero_action_expectation(search):
    s=search;bank=OpeningBank.build(s,5,torch.tensor([1,3,5]));tree=s.tree(-1,0)
    for seat,hid in ((0,1),(1,0),(0,0),(1,1)):
        a=attacker(s,bank,seat);actor=hid.bit_count()%2
        _,node=a.population.node(0,hid);off=int(tree.offsets[node]);deg=int(tree.degrees[node])
        cols=tree.column[off:off+deg]
        joint=s.d.double();joint=joint/joint.sum()
        policy=torch.rand(deg,len(s.d),device=s.d.device);policy/=policy.sum(0)
        prob=action_marginal(joint[None],policy[None],actor)
        baseline=reply_control(s,a,hid,seat,joint,policy,cols)
        corrections=torch.cat([action_correction(prob,baseline[None],torch.tensor([i],device=s.d.device)) for i in range(deg)])
        assert abs(float((prob[0]*corrections[:,0]).sum()))<1e-12
        assert bool(((baseline>=0)&(baseline<=1+1e-12)).all())


def test_precision_plan_uses_pilot_only_and_balanced_separate_variances():
    rng=np.random.default_rng(75);pilots=[]
    for sd in (.18,.03):
        x=rng.normal(size=(64,2))*.1;y=.5-x[:,1]+rng.normal(size=64)*sd
        pilots.append([dict(score=a,controls=b.tolist()) for a,b in zip(y,x)])
    plan=sample_plan(pilots)
    assert plan['planned'][0]>=64 and plan['planned'][1]>=1024
    records=[]
    for seat,n in enumerate(plan['planned']):
        for i in range(n):records.append(dict(seat=seat,score=.5+(i%2)*.01,controls=[0.,0.]))
    summary=summarize(records,plan)
    assert summary['complete'] and summary['balanced']['half_width_pp']<1
    assert not summarize(records[:-1],plan)['complete']
