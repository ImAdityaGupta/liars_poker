"""Exact legal continuation matrices from a compact self-play policy.

The two learned seat policies are averaged into one actor-relative policy.
Using it on both sides restores seat symmetry; the complete game's DAG backup
then computes every pair-of-hands continuation payoff without Monte Carlo.
The frontier search may CALL or enter this fixed continuation. This is an
ablation, not a claim that the compact policy is an equilibrium.
"""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
import torch
from scripts.pbs_last_claim_game import LastClaimGame
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.run_pbs_sog import save
LAB=Path('artifacts/pbs_sog_learning_lab_20261121')


@torch.no_grad()
def symmetric_continuation(game,policy):
    shared=policy.mean(0,keepdim=True).expand_as(policy).clone()
    assert shared.min()>=0
    torch.testing.assert_close(shared.sum(-1),torch.ones_like(shared[...,0]),rtol=2e-6,atol=2e-6)
    assert (shared*~game.legal[None,:,None]).abs().max()==0
    values=game.evaluate(shared)
    torch.testing.assert_close(values[0],-values[1].transpose(-1,-2),rtol=2e-5,atol=2e-6)
    return values[0,1:],shared


@torch.no_grad()
def main(a):
    from scripts.benchmark_pbs_block_d1 import setup
    d,t,c=setup();game=LastClaimGame(d,t);template=ChoiceMatrixValue(d,t)
    for tag in a.methods.split(','):
        src=LAB/'last_claim_v2'/f'{tag}.pt'
        state=torch.load(src,map_location=d.device,weights_only=False)
        values,policy=symmetric_continuation(game,state['policy'])
        dst=LAB/f'matrix_choice_markov_{tag}.pt'
        assert not dst.exists(),'Preserve the existing candidate'
        save(dst,dict(arch='matrix_choice',model={'correction':(values-template.call_utility).cpu()},valid=None,
            construction='Exact full-game payoff of the same symmetrized compact policy in both seats',
            source=str(src),updates=state['updates']))
        print(json.dumps(dict(model=str(dst),bytes=dst.stat().st_size,source=str(src))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--methods',default='rm_1,extragrad_0.25')
    main(p.parse_args())
