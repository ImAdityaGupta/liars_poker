"""Read-only Vast filesystem inspection; handle CLI's string-response bug."""
import argparse
import json
from pathlib import Path
import re
import shlex
import time
import requests
from vastai.api.client import VastClient


def main():
    p=argparse.ArgumentParser();p.add_argument('instance',type=int);p.add_argument('command');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if shlex.split(a.command)[0] not in ('ls','du') or any(x in a.command for x in (';','&','|','`','$','\n')):
        raise ValueError('Only simple read-only ls/du commands allowed')
    key=(Path.home()/'.config/vastai/vast_api_key').read_text().strip()
    client=VastClient(api_key=key,timeout=30,retry=1)
    # The SDK polls only nine seconds and includes a signed URL in timeout
    # exceptions. Poll here instead, without logging that URL.
    response=client.put(f'/instances/command/{a.instance}/',json_data={'command':a.command})
    response.raise_for_status();result=response.json()
    while isinstance(result,str):
        try:result=json.loads(result)
        except json.JSONDecodeError:break
    if isinstance(result,str) and (result.startswith('total ') or re.search(r'(?m)^\d+(?:\.\d+)?[KMGT]?\s+\S',result)):
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(result)
        print(json.dumps(dict(ok=True,output=str(a.output),bytes=len(result),response='inline text')));return
    if isinstance(result,dict) and result.get('success'):
        deadline = time.monotonic() + 300
        last_status = None
        while time.monotonic() < deadline:
            r=requests.get(result['result_url'],timeout=15)
            last_status = r.status_code
            if r.status_code==200:
                output=r.text.replace(result.get('writeable_path','<none>'),'')
                if a.command.startswith('ls ') and not (output.startswith('total ') or re.match(r'^/[^\n]+:',output) or re.match(r'^[dl-][rwx-]{9}', output)):
                    # Keep diagnostic text locally; never print signed response URLs.
                    a.output.parent.mkdir(parents=True,exist_ok=True)
                    a.output.with_suffix('.unexpected.txt').write_text(re.sub(r'https?://\S+','[URL omitted]',output))
                    time.sleep(1);continue
                a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(output)
                print(json.dumps(dict(ok=True,output=str(a.output),bytes=len(output))));return
            time.sleep(1)
        print(json.dumps(dict(ok=False,error='inspection timeout',last_http_status=last_status)));return
    # Do not expose signed result URLs or credentials if the host returns text.
    message=re.sub(r'https?://\S+','[URL omitted]',str(result))[:400]
    print(json.dumps(dict(ok=False,response_type=type(result).__name__,message=message)))


if __name__=='__main__':
    try:main()
    except Exception as error:
        print(json.dumps(dict(ok=False,error_type=type(error).__name__,message='Read-only filesystem query failed; no rental changes')))
