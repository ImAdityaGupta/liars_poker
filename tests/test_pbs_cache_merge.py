import sqlite3
import pytest
from scripts.merge_pbs_query_cache import merge_cache


def make(path,identity,rows):
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE metadata(identity TEXT)')
        db.execute('INSERT INTO metadata VALUES (?)',(identity,))
        db.execute('CREATE TABLE block_arrays(kind TEXT,hid TEXT,data BLOB,PRIMARY KEY(kind,hid))')
        db.executemany('INSERT INTO block_arrays VALUES (?,?,?)',rows)


def test_verified_cache_merge_retains_existing_and_reuses_missing(tmp_path):
    a,b=tmp_path/'source.db',tmp_path/'target.db'
    make(a,'frozen-target',[('query','0x1',b'one'),('query','0x2',b'two')])
    make(b,'frozen-target',[('query','0x1',b'one'),('decision','0x3',b'three')])
    result=merge_cache(a,b);assert result['added']==1
    assert merge_cache(a,b)['added']==0
    with sqlite3.connect(b) as db:assert db.execute('SELECT COUNT(*) FROM block_arrays').fetchone()[0]==3


@pytest.mark.parametrize('identity,data',[('other-target',b'one'),('frozen-target',b'changed')])
def test_mismatch_cannot_mutate_original_cache(tmp_path,identity,data):
    a,b=tmp_path/'source.db',tmp_path/'target.db'
    make(a,identity,[('query','0x1',data),('query','0x2',b'two')])
    make(b,'frozen-target',[('query','0x1',b'one')])
    with pytest.raises(ValueError):merge_cache(a,b)
    with sqlite3.connect(b) as db:assert db.execute('SELECT * FROM block_arrays').fetchall()==[('query','0x1',b'one')]
