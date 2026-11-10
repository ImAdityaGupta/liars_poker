"""Measure compressed dashboard retrieval over an SSH command channel."""
import gzip
import json
from pathlib import Path
import subprocess
import time

if __name__=='__main__':
    for host,port,dashboard in [('175.155.64.241',19239,18805),('ssh3.vast.ai',29368,18804)]:
        command=['ssh','-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes',
                 '-o','ConnectTimeout=15','-p',str(port),'root@'+host,
                 f'curl -fsS --max-time 15 -H Accept-Encoding:gzip http://127.0.0.1:{dashboard}/views']
        start=time.monotonic()
        result=subprocess.run(command,capture_output=True,timeout=45)
        result.check_returncode()
        data=json.loads(gzip.decompress(result.stdout))
        print(json.dumps(dict(port=dashboard,seconds=time.monotonic()-start,bytes=len(result.stdout),active=data['active'])),flush=True)
