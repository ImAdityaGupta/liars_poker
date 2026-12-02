"""Ask only for a transport descriptor for the existing archive subdirectory.

No payload transfer or credentials are printed.
"""
import json
from scripts.manage_old_research_transfer import client,BASE
from vastai.api.storage import copy
result=copy(client(),'V.63635990',None,'/showdown_s6/README.txt','archive-probe-readme.txt')
while isinstance(result,str):result=json.loads(result)
print(json.dumps(dict(success=result.get('success'),fields=list(result),message=result.get('msg'))))
if result.get('success'):
    (BASE/'volume_transport.json').write_text(json.dumps({k:result[k] for k in ('src_addr','src_port') if k in result},indent=2))
