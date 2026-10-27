"""Independent range, rollout, terminal-action and ordinary-D1 replay checks."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cfr69_two_reply_attack import RootEvaluator,continuations
from scripts.benchmark_cfr69_p2_four_claim import rollout
from scripts.evaluate_cfr69_two_reply_attack import play
from scripts.evaluate_cfr69_neural_suffix import play as old_play
from scripts.run_cfr69_nested_table_first import write_json

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args()
    torch.set_num_threads(1);t=time.time();ev=RootEvaluator(a.root,'M10');rng=np.random.default_rng(3419)
    range_error=0
    for c,r,b in [(0,1,2),(1,20,40),(20,40,60),(65,66,67)]:
        weights=ev.joint*ev.opening[:,c,None]*ev.response[ev.lookup2[c,r],:,b+1,None]
        hid=(1<<c)|(1<<r)|(1<<b)
        expected=ev.br.blockers*ev.br._reach(hid,1)[None,:]
        actual=weights.T
        am=actual.sum(1);em=expected.sum(1);assert np.array_equal(am>0,em>0)
        good=am>0
        error=float(np.max(np.abs(actual[good]/am[good,None]-expected[good]/em[good,None])))
        range_error=max(range_error,error);assert error<1e-10
    roots=[(0,1,2,3),(1,12,25,40),(20,40,60,67),(30,40,65,68)]
    deals=ev.pairs[rng.choice(len(ev.pairs),128)]
    draws=rng.random((len(deals),70),dtype=np.float32)
    mixed=continuations(ev.e,np.repeat(np.array(roots),32,axis=0),deals[:,0],deals[:,1],draws)
    reference=[]
    for i,r in enumerate(roots):
        part=slice(i*32,(i+1)*32)
        reference.append(rollout(ev.e,r,deals[part,0],deals[part,1],draws[part],cached=True))
    np.testing.assert_allclose(mixed,np.concatenate(reference),atol=3e-5,rtol=0)
    terminal_index=int(np.flatnonzero((ev.triples==[65,66,67]).all(1))[0]);v=ev.evaluate(terminal_index)
    assert (v['stderr']==0).all() and v['q'].shape==(126,2)
    before=old_play(ev.policy,0,deals,draws,br=ev.br)
    after,reaches,ends=play(ev.policy,deals,draws,'D1',{},None)
    np.testing.assert_allclose(before,after,atol=1e-7,rtol=0)
    assert abs(float(ends.sum())-len(deals))<1e-3
    assert np.all(reaches[:,1]<=reaches[:,0]+1e-7)
    info=dict(seconds=time.time()-t,max_posterior_error=range_error,
        mixed_rollout_max_error=float(np.abs(mixed-np.concatenate(reference)).max()),
        ordinary_D1_replay_max_error=float(np.abs(before-after).max()),
        exact_final_claim=True,termination_mass_conserved=True)
    write_json(a.root/'checks.json',info);print(json.dumps(info))

if __name__=='__main__':main()
