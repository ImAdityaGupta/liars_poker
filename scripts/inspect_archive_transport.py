"""Read only filtered copy daemon diagnostics for the owned archive endpoints."""
import concurrent.futures,json,re
from scripts.manage_old_research_transfer import client,BASE
from vastai.api.instances import logs

def check(i):
    try:
        value=logs(client(),i,tail='80',filter='rsync',daemon_logs=True)
        text=value if isinstance(value,str) else json.dumps(value)
        text=re.sub(r'https?://\S+','[URL omitted]',text)
        text=re.sub(r'(?i)(api[_-]?key|authorization|token)[=: ]+\S+',r'\1=[redacted]',text)
        (BASE/f'transport_{i}.txt').write_text(text)
        return dict(id=i,text=text[-5500:])
    except Exception as e:return dict(id=i,error=type(e).__name__)

if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for result in pool.map(check,[63415361,63635990]):print(json.dumps(result),flush=True)
