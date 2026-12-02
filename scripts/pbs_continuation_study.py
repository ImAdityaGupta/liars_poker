"""Common artifact paths and durable progress for the continuation-game study."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import gc
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT=LAB/'continuation_games_20261126'
SOURCE=LAB/'matrix_fit_review_20261122/projected_payoff.pt'

def read(p):return json.loads(p.read_text()) if p.exists() else {}
def atomic(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,allow_nan=False));tmp.replace(p)
def save(p,v):
    import torch
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');torch.save(v,tmp);tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def event(**v):
    v=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**v)
    atomic(OUT/'status.json',v)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)
def clean():
    import torch
    gc.collect();torch.cuda.empty_cache()
def setup():
    from scripts.run_pbs_m_structure import setup as original_setup
    return original_setup(SOURCE)
