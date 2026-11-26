"""Whole-game adapter smoke against the unchanged cached D1(N006).

This is not a fresh own-attacker score. Read the old cache without writing it;
new entries go to a separate small overlay. No full cache copy is needed.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import io
import json
from pathlib import Path
import sqlite3
import sys
import time
import zlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_block_response_service import BlockQueryStore, BlockPopulation, BlockD1
from scripts.pbs_d1_precision import load_bank, walk
from scripts.pbs_matrix_extension import make_agent
from scripts.pbs_compact_block_search import CompactBlockSearch
from scripts.run_pbs_recursive_screen import event, report, OUT
from scripts.run_pbs30 import atomic_json


class ReadThroughStore:
    def __init__(self, source, overlay, identity):
        self.base = sqlite3.connect(Path(source).resolve().as_uri()+'?mode=ro',uri=True)
        expected=json.dumps(dict(schema='block-d1-v1',target=identity),sort_keys=True)
        if self.base.execute('SELECT identity FROM metadata').fetchone()[0] != expected:
            self.base.close(); raise ValueError('Base attacker identity mismatch')
        self.overlay=BlockQueryStore(overlay,identity)

    def get(self,kind,hid):
        result=self.overlay.get(kind,hid)
        if result is not None:return result
        row=self.base.execute('SELECT data FROM block_arrays WHERE kind=? AND hid=?',(kind,hex(int(hid)))).fetchone()
        if row is None:return None
        with np.load(io.BytesIO(zlib.decompress(row[0])),allow_pickle=False) as f:
            return tuple(f[k].copy() for k in sorted(f.files))

    def put(self,*args): self.overlay.put(*args)
    def commit(self): self.overlay.commit()
    def close(self): self.overlay.close(); self.base.close()


@torch.no_grad()
def run():
    d,t,c=setup();base=Path('artifacts/pbs_n006_precision_20261117')
    identity=json.loads((base/'manifest.json').read_text())['identity']
    event(kind='playable_smoke_loading',mode='play')
    bank=load_bank(base/'opening',identity);model=make_agent('N006',d,t,c,{}).search
    results=[]
    for seat,game in ((0,1),(1,13)):
        store=ReadThroughStore(f'artifacts/pbs_handoff_20261118/queries_p{seat+1}.sqlite',
            OUT/f'play_overlay_p{seat+1}.sqlite',dict(**identity,seat=seat))
        try:
            pop=BlockPopulation(model,seat,512,8,seed=identity['seed'],batch=4,store=store,
                log=lambda **kw:event(mode='play',**kw),opening_bank=bank)
            attacker=BlockD1(pop)
            prefix=torch.load(base/'prefixes'/f'confirmation_p{seat+1}_{game:05d}.pt',map_location='cpu',weights_only=False)
            for depth in (2,4):
                destination=OUT/f'play_seat{seat}_game{game}_base{depth}.json'
                if destination.exists():results.append(json.loads(destination.read_text()));continue
                policy=CompactBlockSearch(model,base_depth=depth,mass_budget=.001,
                    selection_updates=16,added_edges=16000,deviation_share=.25)
                start=time.perf_counter()
                score=walk(policy,attacker,seat,prefix['job']['seed'],state=prefix,
                    log=lambda **kw:event(mode='play',base_depth=depth,game=game,**kw))
                record=dict(seat=seat,game=game,base_depth=depth,seconds=time.perf_counter()-start,
                    score=score,last_search=policy.last_metrics)
                atomic_json(destination,record);results.append(record);store.commit()
        finally:store.close()
    report('Whole-game adapter smoke completed in both seats with both depth structures. '
        'Same frozen opening and D1(N006); these four selected games are correctness checks, not strength estimates.\n\n'
        +'\n'.join(f"- P{r['seat']+1}, base {r['base_depth']}: {r['score']['plies']} public actions, {r['seconds']:.2f}s." for r in results))
    event(kind='complete',mode='play',games=len(results))


if __name__=='__main__':
    try:run()
    except Exception:
        import traceback
        event(kind='failed',mode='play',error=traceback.format_exc());raise
