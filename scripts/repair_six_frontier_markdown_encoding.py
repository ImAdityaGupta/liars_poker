"""Repair isolated Windows-1252 bytes appended to this UTF-8 study log."""
from pathlib import Path
import json

root=Path(__file__).resolve().parents[1]
path=root/'docs/experiments/showdown_rank6/2026-12-01_03-45-00_six_ply_frontier_refitting.md'
raw=path.read_bytes()
text=raw.decode('utf-8',errors='surrogateescape')
bad=[(i,ord(c)-0xdc00) for i,c in enumerate(text) if 0xdc80<=ord(c)<=0xdcff]
if bad:
    backup=root/'artifacts/pbs_six_frontier_20261201/markdown_before_encoding_repair.bin'
    assert not backup.exists()
    backup.write_bytes(raw)
    text=''.join(bytes([ord(c)-0xdc00]).decode('cp1252') if 0xdc80<=ord(c)<=0xdcff else c for c in text)
    tmp=path.with_suffix('.encoding.tmp')
    tmp.write_text(text,encoding='utf-8',newline='')
    tmp.replace(path)
    path.read_text(encoding='utf-8',errors='strict')
print(json.dumps(dict(repaired_bytes=bad)))
