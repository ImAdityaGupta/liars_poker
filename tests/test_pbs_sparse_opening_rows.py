import hashlib,json
import numpy as np
import pytest
import torch
import zstandard as zstd
from scripts.pbs_sparse_opening_rows import selected_rows


def test_stream_selected_rows_and_verify_unselected_bytes(tmp_path):
    raw=np.arange(3*19*5,dtype=np.float32).reshape(3,19,5);blob=raw.tobytes()
    (tmp_path/'sampled.zst').write_bytes(zstd.ZstdCompressor().compress(blob))
    spec=dict(shape=list(raw.shape),dtype='float32',sha256=hashlib.sha256(blob).hexdigest())
    (tmp_path/'arrays.json').write_text(json.dumps(dict(sampled=spec)))
    rows,index=selected_rows(tmp_path,'sampled',[18,0,7,7],chunk_bytes=57)
    torch.testing.assert_close(rows,torch.from_numpy(raw[:,[0,7,18]].copy()))
    assert index=={0:0,7:1,18:2}
    corrupt=raw.copy();corrupt[1,9,3]+=1
    (tmp_path/'sampled.zst').write_bytes(zstd.ZstdCompressor().compress(corrupt.tobytes()))
    with pytest.raises(AssertionError,match='checksum'):selected_rows(tmp_path,'sampled',[0,7,18],chunk_bytes=57)
