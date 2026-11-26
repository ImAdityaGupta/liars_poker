"""Deterministic continuation games for the coherent-leaf ablation.

The raise option uses only the acting private hand and the unconditional deal
prior to choose a legal raise. Its opponent then CALLs. The payoff matrix is
exact for this policy. The zero option is a fictitious draw diagnostic, not a
legal continuation policy or a bound on the real game.
"""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.run_pbs_sog import save
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')


@torch.no_grad()
def prior_raise_matrices(d,t):
    k=t.shape[-1];h=len(d);call=1-2*t.permute(2,0,1)
    payoff=call.clone();chosen=torch.full((k,h),-1,device=d.device,dtype=torch.long)
    for last in range(k-1):
        options=-call[last+1:]
        values=(options*d[None]).sum(2)
        choice=values.argmax(0)
        chosen[last]=last+1+choice
        payoff[last]=options[choice,torch.arange(h,device=d.device)]
    return payoff,chosen


@torch.no_grad()
def main(a):
    torch.set_num_threads(1);d,t,c=game55('cpu')
    net=ChoiceMatrixValue(d,t);u,chosen=prior_raise_matrices(d,t)
    for name,payoff,note in (
        ('prior_raise',u,'Acting hand selects its best legal raise versus unconditional compatible-hand prior; opponent then CALLs.'),
        ('zero',torch.zeros_like(u),'Fictitious zero-utility continuation. Diagnostic only, not an actual legal policy.'),
    ):
        correction=payoff-net.call_utility
        path=OUT/f'matrix_choice_{name}.pt'
        assert not path.exists(),'Preserve previously prepared models'
        save(path,dict(arch='matrix_choice',model={'correction':correction},valid=None,
                       construction=note,chosen_raise=chosen if name=='prior_raise' else None))
        print(json.dumps(dict(model=str(path),bytes=path.stat().st_size,construction=note)),flush=True)


if __name__=='__main__':main(argparse.ArgumentParser().parse_args())
