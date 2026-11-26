"""Copy only missing rows between identically fingerprinted attacker caches.

Both caches must describe the same frozen target, seed, particle population,
update count, seat and service implementation. No scoring records or defender
search states are imported. Existing destination rows are never replaced.
"""
from pathlib import Path
import sqlite3


def merge_cache(source,destination):
    source,destination=Path(source).resolve(),Path(destination).resolve()
    assert source!=destination and source.exists() and destination.exists()
    db=sqlite3.connect(destination,timeout=2,uri=True)
    try:
        db.execute('ATTACH DATABASE ? AS incoming',(source.as_uri()+'?mode=ro',))
        a=db.execute('SELECT identity FROM metadata').fetchall()
        b=db.execute('SELECT identity FROM incoming.metadata').fetchall()
        if len(a)!=1 or a!=b:raise ValueError('Attacker cache identities differ')
        conflicts=db.execute('SELECT COUNT(*) FROM block_arrays AS a JOIN incoming.block_arrays AS b USING(kind,hid) WHERE a.data != b.data').fetchone()[0]
        if conflicts:raise ValueError(f'{conflicts} overlapping attacker rows differ; no merge performed')
        before=db.execute('SELECT COUNT(*) FROM block_arrays').fetchone()[0]
        db.execute('INSERT OR IGNORE INTO block_arrays SELECT kind,hid,data FROM incoming.block_arrays')
        db.commit()
        after=db.execute('SELECT COUNT(*) FROM block_arrays').fetchone()[0]
        return dict(before=before,after=after,added=after-before,source=str(source),destination=str(destination))
    finally:
        db.close()
