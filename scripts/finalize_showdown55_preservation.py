"""Verify preserved opening rows cheaply and publish a portable reference catalog."""
import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np
import zstandard as zstd

ROOT=Path(__file__).resolve().parents[1]
BACKUP=ROOT/'artifacts/showdown55_references_20261129'
LAB='artifacts/pbs_sog_learning_lab_20261121'

if __name__=='__main__':
    receipt=json.loads((BACKUP/'verified.json').read_text())
    assert receipt['stage']=='verified' and receipt['verified_files']==receipt['total_files']
    manifest=json.loads((BACKUP/'manifest.json').read_text())
    rows=[]
    for policy,folder,source in [
        ('G50',f'{LAB}/matrix_refit_20261125/refit/opening_4096','pbs_opening_actions_G50_20261129.json'),
        ('2x2_50',f'{LAB}/continuation_games_20261126/final/opening','pbs_opening_actions_2x2_50_20261129.json')]:
        path=BACKUP/folder
        complete=json.loads((path/'complete.json').read_text())
        spec=complete['arrays']['p0'];assert spec['shape'][0]==1 and spec['shape'][-1]==246
        length=69*246*np.dtype(spec['dtype']).itemsize
        with (path/'p0.zst').open('rb') as f,zstd.ZstdDecompressor().stream_reader(f) as stream:
            buf=bytearray()
            while len(buf)<length:
                block=stream.read(length-len(buf));assert block;buf.extend(block)
        root=np.frombuffer(buf,dtype=spec['dtype']).reshape(69,246).T
        expected=np.array(json.loads((ROOT/'docs/data'/source).read_text())['root_policy'])[:,1:]
        assert np.array_equal(root,expected), 'Restored root differs from GPU diagnostic'
        rows.append(dict(policy=policy,opening=folder,root_rows_bit_identical=True,
                         creation_identity=complete['identity']))
    code=BACKUP/'artifacts/showdown55_references_20261129/source.tar.gz'
    with tarfile.open(code) as tar:
        members={r.name for r in tar.getmembers()}
        for name in ['scripts/pbs_final_engine.py','scripts/pbs_final_evaluate.py',
                     'scripts/pbs_regularized_gadget.py','scripts/pbs_sog_committed.py',
                     'scripts/pbs_large_search.py','scripts/pbs_continuation_game_engine.py',
                     'liars_poker/core.py']:
            assert name in members,name
        assert 'pyproject.toml' in members or 'requirements.txt' in members
    a011=ROOT/'artifacts/pbs_pairwise_plan_20261113/models/A011.pt'
    assert hashlib.sha256(a011.read_bytes()).hexdigest()=='a88dc90d0f475195c3875d3bfaec12e58c20e1e29b3f97bfe01ccfb1238629ca'
    result=dict(verified=receipt,manifest=manifest,policies=rows,
                existing_A011_model='artifacts/pbs_pairwise_plan_20261113/models/A011.pt',
                existing_H152_archive='artifacts/hybrid152k_backup_20261110/hybrid152k_20261110.tar.zst',
                scope='Playable policies and source/results, not resumable CFR state; no deletions')
    (ROOT/'docs/data/showdown55_reference_preservation_20261129.json').write_text(json.dumps(result,indent=2))
    (BACKUP/'README.md').write_text('''# Preserved six-rank 5v5 search references

See `manifest.json` and `verified.json` for hashes and verification.
Both downloaded root policies were also compared bit-for-bit with the GPU diagnostic.

Copy the nested `artifacts/` directory to a restored repository root. Extract
`artifacts/showdown55_references_20261129/source.tar.gz` into that root; it
contains the current runtime source and dependency files, not a VM image.
The scores/provenance archive in the same directory preserves completed scores.
Do not rebuild the opening to use a saved policy.

- G50: `artifacts/pbs_sog_learning_lab_20261121/matrix_refit_20261125/refit/opening_4096`,
  `matrix_refit_20261125/refitted_M.pt`, alpha=0.5. G0/G100 share these files;
  use alpha=0 or 1. Later: 64k extra edges, 1024 updates, commit to frontier.
- 2x2_50: `artifacts/pbs_sog_learning_lab_20261121/continuation_games_20261126/final/opening`,
  `continuation_games_20261126/fit512/game/model.pt`, alpha=0.5.
  Complete recipe and identities are in the saved selection and opening receipts.

The original setup matrix is retained because current loader entry points read it.
H152 and A011 remain in their existing separate laptop archives/model directories.
No replay buffers or resumable CFR construction checkpoints are included here.
No VM artifact was deleted by making this backup.
''',encoding='utf-8')
    print(json.dumps(dict(passed=True,bytes=manifest['bytes'],policies=[r['policy'] for r in rows],
                         decompressed_arrays=receipt['decompressed_arrays_verified'],free_gib=receipt['free_gib'])))
