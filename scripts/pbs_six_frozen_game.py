"""Make each long solve independent of the old research artifact hierarchy."""
import json
from pathlib import Path
import torch
from scripts.pbs_six_common import atomic,sha
from scripts.pbs_continuation_game_engine import ContinuationGameBank


def frozen_game(folder,claims):
    torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    path=folder/'environment.pt';manifest=folder/'environment.json'
    if manifest.exists():
        meta=json.loads(manifest.read_text())
        if meta['claims']!=claims or sha(path)!=meta['sha256']:raise ValueError('Frozen game identity mismatch')
        env=torch.load(path,map_location='cuda',weights_only=True)
        d,t,c=env['d'],env['truth'],env['hand_counts'];net=ContinuationGameBank(d,t,env['experts'])
    else:
        from scripts.run_pbs_continuation_policy import load
        d,t,c,net,source=load('game',512)
        if claims<t.shape[-1]:
            t=t[:,:,:claims].contiguous();net=ContinuationGameBank(d,t,net.experts[:claims])
        if claims!=t.shape[-1]:raise ValueError('Claim count mismatch')
        temp=path.with_suffix('.tmp')
        torch.save(dict(d=d.cpu(),truth=t.cpu(),hand_counts=c.cpu(),experts=net.experts.detach().cpu()),temp)
        temp.replace(path)
        meta=dict(claims=claims,hands=len(d),source=str(source),matrix_sha256=sha(source),sha256=sha(path))
        atomic(manifest,meta)
    net.requires_grad_(False)
    return d,t,c,net,path,meta
