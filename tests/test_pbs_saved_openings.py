import hashlib
import json
from types import SimpleNamespace
import pytest
import torch
import zstandard as zstd
from scripts.pbs_saved_openings import load_opening
from scripts.pbs_fast_query_population import prefetch_edges


def test_opening_archive_roundtrip_and_identity(tmp_path):
    folder=tmp_path/'GSG';folder.mkdir()
    (tmp_path/'manifest.json').write_text(json.dumps({'passed':True}))
    identity={'policy':'frozen'};draws=torch.tensor([1,5])
    torch.save(dict(topology={'edges':3},edges=(0,1,2),seconds=17.,raw_beliefs=True,draws=draws,identity=identity),folder/'metadata.pt')
    expected={name:torch.arange(12,dtype=torch.float32).reshape(2,3,2)+i for i,name in enumerate(('mean','sampled','belief'))}
    specs={}
    for name,a in expected.items():
        raw=a.numpy().tobytes();(folder/(name+'.zst')).write_bytes(zstd.ZstdCompressor().compress(raw))
        specs[name]=dict(shape=list(a.shape),dtype='float32',sha256=hashlib.sha256(raw).hexdigest())
    (folder/'arrays.json').write_text(json.dumps(specs))
    bank,restored=load_opening(folder,identity)
    assert torch.equal(restored,draws) and bank.raw_beliefs and bank.seconds==17.
    for name,a in expected.items():assert torch.equal(getattr(bank,name),a)
    with pytest.raises(ValueError,match='different frozen policy'):load_opening(folder,{'policy':'changed'})
    specs['mean']['sha256']='wrong';(folder/'arrays.json').write_text(json.dumps(specs))
    with pytest.raises(ValueError,match='checksum'):load_opening(folder,identity)


def test_prefetch_preserves_requested_deep_rows():
    topo=SimpleNamespace(e=100000,masks=[0,1,3,7,15],degree=[3]*5,outgoing=lambda n:list(range(n*3,n*3+3)))
    result=prefetch_edges(topo,[99999],246,cap=8)
    assert set([99999,0,1,2,3,4,5])<=set(result)
    assert 9 not in result  # deeper nodes are not eagerly exported


def test_live_preservation_hook_upgrades_only_after_verified_backup(tmp_path,monkeypatch):
    """Exercise the actual safe-boundary migration on tiny live generator banks."""
    from pathlib import Path
    from scripts.pbs_general_block_response import GeneralPopulation,Packet
    from scripts.pbs_fast_query_population import FastPopulation
    from scripts.pbs_opening_checkpoint_hook import checkpoint_and_pause
    import os
    repo=Path(__file__).resolve().parents[1]
    root=tmp_path/'artifacts/pbs_own_d1_20261119';(root/'optimization').mkdir(parents=True)
    (tmp_path/'scripts').mkdir()
    names=['pbs_fast_query_population.py','pbs_query_workspaces.py','pbs_gsg_fast_leaf.py']
    code={}
    for name in names:
        raw=(repo/'scripts'/name).read_bytes();(tmp_path/'scripts'/name).write_bytes(raw)
        code[name]=hashlib.sha256(raw).hexdigest()
    (root/'optimization/fast_query_gate.json').write_text(json.dumps(dict(passed=True,code=code)))
    backup=root/'before.pt';backup.write_bytes(b'original state')
    state=root/'state.pt';state.write_bytes(b'hooked state')
    (root/'preservation_hook.json').write_text(json.dumps(dict(backup=str(backup),path=str(state))))
    scope={}
    exec(compile('def target(tag, bank, ds, identity, attackers):\n    yield tag\n','run_pbs_general_d1.py','exec'),scope)
    generators=[];populations=[]
    for tag in ('HALF0','GSG','A011'):
        bank=Packet(None,torch.ones(1,3,2),torch.ones(2,3,2),torch.ones(2,3,2),(0,1,2),1.)
        agent=SimpleNamespace(d=torch.eye(2),t=torch.zeros(2,2,5))
        pop=GeneralPopulation(agent,0,bank,[1,2],particles=2);populations.append(pop)
        g=scope['target'](tag,bank,torch.tensor([1,2]),dict(target=tag),[SimpleNamespace(population=pop)])
        next(g);generators.append(g)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os,'kill',lambda *args:pytest.fail('Successful migration must not stop the worker'))
    assert checkpoint_and_pause()=={'opening_preservation':True}
    assert all(isinstance(p,FastPopulation) for p in populations)
    assert state.read_bytes()==b'original state'
    manifest=json.loads((root/'preserved_openings/manifest.json').read_text())
    assert manifest['passed'] and set(manifest['banks'])=={'HALF0','GSG','A011'}
    for tag in manifest['banks']:
        bank,draws=load_opening(root/'preserved_openings'/tag,dict(target=tag))
        assert torch.equal(bank.mean,torch.ones(1,3,2))
