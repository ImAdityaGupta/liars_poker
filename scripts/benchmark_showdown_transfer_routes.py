"""Small bounded tests of direct and proxy SSH routes; no artifact writes."""
import concurrent.futures
from pathlib import Path
import subprocess
import time
import json

def check(item):
    name,host,port,upload=item
    cmd=['ssh','-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes','-o','StrictHostKeyChecking=accept-new',
         '-o','ConnectTimeout=10','-p',str(port),'root@'+host]
    cmd += ['dd of=/dev/null bs=1048576 status=none' if upload else 'dd if=/dev/zero bs=1048576 count=8 status=none']
    start=time.time()
    try:
        result=subprocess.run(cmd,input=b'\0'*(8*2**20) if upload else None,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=40)
        return dict(route=name,seconds=time.time()-start,code=result.returncode)
    except subprocess.TimeoutExpired:
        return dict(route=name,timeout=True)

if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for r in pool.map(check,[('source-direct','180.70.178.129',60921,False),('source-proxy','ssh2.vast.ai',29054,False),
                                 ('destination-direct','179.255.115.6',41237,True),('destination-proxy','ssh3.vast.ai',29368,True)]):
            print(json.dumps(r),flush=True)
