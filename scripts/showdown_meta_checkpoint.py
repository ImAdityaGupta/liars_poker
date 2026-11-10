"""Bounded-memory, verified lossless compression for resumable Torch state."""
import hashlib,json,tempfile,time,os,shutil
from pathlib import Path
import torch


def save_compressed(state,path):
    import zstandard as zstd
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    digest=hashlib.sha256();size=0;start=time.perf_counter()
    class HashingWriter:
        def __init__(self,writer):self.writer=writer
        def write(self,data):
            nonlocal size
            digest.update(data);size+=len(data)
            return self.writer.write(data)
        def flush(self):self.writer.flush()
        def tell(self):return size
    with tmp.open('wb') as raw:
        with zstd.ZstdCompressor(level=3,threads=2,write_checksum=True).stream_writer(raw,closefd=False) as writer:
            torch.save(state,HashingWriter(writer))
    # Verify every uncompressed byte before replacing a previously valid save.
    restored=hashlib.sha256();restored_size=0
    with tmp.open('rb') as raw,zstd.ZstdDecompressor().stream_reader(raw) as reader:
        while chunk:=reader.read(8*2**20):restored.update(chunk);restored_size+=len(chunk)
    if restored.digest()!=digest.digest() or restored_size!=size:
        raise IOError('Compressed checkpoint verification failed; previous save retained')
    # Keep one previous verified generation, including across atomic replacement.
    if path.exists():
        previous=path.with_name(path.name+'.previous')
        previous_tmp=previous.with_name(previous.name+'.tmp')
        previous_tmp.unlink(missing_ok=True)
        try:os.link(path,previous_tmp)
        except OSError:shutil.copyfile(path,previous_tmp)
        previous_tmp.replace(previous)
    tmp.replace(path)
    result=dict(iteration=state['iteration'],uncompressed_bytes=size,compressed_bytes=path.stat().st_size,
                sha256_uncompressed=digest.hexdigest(),verified=True,seconds=time.perf_counter()-start)
    meta=path.with_suffix(path.suffix+'.json');mt=meta.with_suffix(meta.suffix+'.tmp')
    mt.write_text(json.dumps(result,indent=2));mt.replace(meta)
    return result


def load_checkpoint(path):
    path=Path(path)
    if not (path.name.endswith('.zst') or path.name.endswith('.zst.previous')):
        return torch.load(path,map_location='cpu',weights_only=True)
    import zstandard as zstd
    # Torch's ZIP reader seeks. Spill to disk, never materialize the whole
    # decompressed archive as Python bytes alongside the loaded tensor state.
    with tempfile.TemporaryFile(dir=path.parent) as tmp:
        with path.open('rb') as raw,zstd.ZstdDecompressor().stream_reader(raw) as reader:
            while chunk:=reader.read(8*2**20):tmp.write(chunk)
        # Zstandard validates the embedded frame checksum. The SHA sidecar is
        # audit metadata only: a crash between the two atomic replacements can
        # leave an older sidecar beside a valid newer checkpoint.
        tmp.seek(0)
        return torch.load(tmp,map_location='cpu',weights_only=True)
