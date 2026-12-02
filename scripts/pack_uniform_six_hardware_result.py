import json
from pathlib import Path
import tarfile
from scripts.pbs_six_common import OUT,sha

def main():
    output=Path('/root/hardware-results.tar.gz')
    with tarfile.open(output,'w:gz',compresslevel=1) as tar:
        for folder in (OUT/'hardware',OUT/'hardware_grown',OUT/'hardware_full10m'):
            if folder.exists():
                for p in folder.iterdir():
                    if p.is_file():tar.add(p,arcname=str(p.relative_to(OUT)),recursive=False)
        if Path('/root/hardware_benchmark.log').exists():
            tar.add('/root/hardware_benchmark.log',arcname='worker.log',recursive=False)
    print(json.dumps(dict(bytes=output.stat().st_size,sha256=sha(output))))

if __name__=='__main__':main()
