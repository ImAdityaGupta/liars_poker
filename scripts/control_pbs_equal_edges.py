"""Pause current evaluation in memory for the user-requested equal-edge study."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.control_pbs_leaf_study import atomic, identity, same, utc
LAB = ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT = LAB/'equal_edge_allocation_20261124'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def main(resume=False):
    OUT.mkdir(parents=True, exist_ok=True)
    receipt = OUT/'pause.json'
    if resume:
        row = read(receipt)
        if not row or row.get('resumed'): return
        assert all(same(p) for p in row['paused']), 'A suspended evaluator disappeared'
        for saved in row['metadata']:
            atomic(Path(saved['path']), saved['value'])
        for p in reversed(row['paused']): os.kill(p['pid'], signal.SIGCONT)
        row.update(resumed=True, resumed_utc=utc()); atomic(receipt, row)
        print(json.dumps(dict(resumed=[p['pid'] for p in row['paused']]))); return
    previous = read(receipt)
    if previous and not previous.get('resumed'):
        assert all(same(p) and identity(p['pid'])['state'] in ('T','t') for p in previous['paused'])
        print(json.dumps(dict(already_paused=[p['pid'] for p in previous['paused']]))); return
    paused, metadata = [], []
    def stop(saved, names):
        if not saved or not same(saved): return False
        live = identity(saved['pid'])
        assert any(Path(arg).name in names for arg in live['command']), live
        if live['state'] in ('T','t'): return False
        os.kill(live['pid'], signal.SIGSTOP)
        for _ in range(100):
            if identity(live['pid'])['state'] in ('T','t'): break
            time.sleep(.01)
        else: raise RuntimeError('Process did not pause')
        paused.append(live); return True
    try:
        old = LAB/'deviation_allocation_20261124'
        q = read(old/'queue.json')
        if stop(q.get('owner'), {'queue_pbs_deviation_allocation.py'}):
            q = read(old/'queue.json')
            stop(q.get('child'), {'run_pbs_deviation_allocation.py'})
            for file in ('queue.json','status.json'):
                path = old/file; original = read(path)
                metadata.append(dict(path=str(path), value=original))
                atomic(path, dict(original, stage='paused_for_equal_edges', paused_utc=utc()))
        # If the allocation queue completed just before our pause, it may have
        # restored the H152 match (or that match may have restored five-search).
        five = LAB/'five_search_20261124'
        m = read(five/'c4_vs_hybrid152'/'owner.json')
        if stop(m.get('owner'), {'run_pbs_c4_hybrid.py'}):
            m = read(five/'c4_vs_hybrid152'/'owner.json')
            stop(m.get('child'), {'run_pbs_c4_hybrid.py'})
        q = read(five/'supervisor.json')
        stop(q.get('child'), {'run_pbs_five_search.py'})
        row = dict(utc=utc(), paused=paused, metadata=metadata, resumed=False)
        atomic(receipt, row)
        print(json.dumps(dict(paused=[p['pid'] for p in paused], utc=row['utc'])))
    except Exception:
        for saved in metadata: atomic(Path(saved['path']), saved['value'])
        for p in reversed(paused):
            if same(p): os.kill(p['pid'], signal.SIGCONT)
        raise


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true')
    main(parser.parse_args().resume)
