"""Print only non-secret status fields for the two migration rentals."""
import json,os,subprocess,sys
from pathlib import Path

cli=Path(sys.executable).with_name('vastai.exe' if os.name=='nt' else 'vastai')
r=subprocess.run([str(cli),'show','instances','--raw'],capture_output=True,text=True,check=True)
rows=json.loads(r.stdout)
if isinstance(rows,dict):rows=rows['instances']
fields=('id','actual_status','intended_status','disk_space','dph_total','ssh_host','ssh_port')
if '--prices' in sys.argv:
    fields=('id','actual_status','disk_space')+tuple(sorted({k for row in rows for k in row if any(s in k.lower() for s in ('dph','cost','price'))}))
print(json.dumps([{key:row.get(key) for key in fields} for row in rows if row.get('id') in (63261329,63415361)],indent=2))
