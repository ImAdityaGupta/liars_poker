"""Adaptive two-ply opening at saved C2's uniform-four-ply edge budget.

Reuse the validated allocation builder and scorer unchanged. C2 is read-only.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from scripts import run_pbs_deviation_allocation as allocation
from scripts.control_pbs_leaf_study import atomic,utc
from scripts.pbs_gsg_search import edge_count

OUT=allocation.base.LAB/'equal_edge_allocation_20261124'
REPORT=ROOT/'docs/experiments/showdown_rank6/2026-11-24_18-08-00_equal_edge_adaptive_opening.md'
SPEC=dict(name='adaptive_equal_c2',label='Adaptive 2-ply, C2 edge budget',plan='adaptive_equal_c2',
          cost_power=0.,depth=2,extra=1021683,passes=16,later=4096)


def configure():
    assert edge_count(69,2,True)==2552
    assert edge_count(69,4,True)==1024235
    assert SPEC['extra']+edge_count(69,2,True)==edge_count(69,4,True)
    five=allocation.base.LAB/'five_search_20261124'
    c2_path=five/'openings/opening4ply/complete.json'
    c2=json.loads(c2_path.read_text())
    assert c2['metrics']['edges']==1024235 and c2['metrics']['updates']==4096
    reference=dict(utc=utc(),candidate='c2_uniform4',result=json.loads((five/'c2_uniform4/result.json').read_text()),
                   opening=c2['metrics'],opening_manifest_sha256=hashlib.sha256(c2_path.read_bytes()).hexdigest(),
                   source=str(c2_path),note='Saved C2 only: no rebuilding or rescoring.')
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'reference_c2.json'
    if path.exists():
        saved=json.loads(path.read_text())
        assert saved['opening_manifest_sha256']==reference['opening_manifest_sha256']
    else:atomic(path,reference)
    allocation.OUT=OUT;allocation.REPORT=REPORT;allocation.SPECS=[SPEC]
    original=allocation.identity
    wrapper_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    def frozen_identity(spec,net,updates):
        value=original(spec,net,updates)
        value.update(equal_edge_runner=wrapper_hash,c2_edges=1024235,
                     c2_opening_manifest=reference['opening_manifest_sha256'])
        return value
    allocation.identity=frozen_identity


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['smoke','run'],default='run')
    parser.add_argument('--games',type=int,default=192)
    a=parser.parse_args();a.candidate=None
    assert a.games>0 and a.games%64==0
    configure()
    try:
        allocation.main(a)
        if a.mode=='smoke':
            smoke=json.loads((OUT/'smoke_adaptive_equal_c2.json').read_text())
            shortfall=1024235-smoke['metrics']['edges']
            assert 0<=shortfall<64, f'Unexpected edge shortfall {shortfall}'
            atomic(OUT/'equal_edge_smoke.json',dict(passed=True,utc=utc(),edge_shortfall=shortfall,
                  smoke=smoke,reference_edges=1024235))
    except Exception:
        allocation.event(stage='failed',error=traceback.format_exc());raise
