"""Read-only check of our archive contract; no files or rentals are changed."""
import json
from scripts.manage_old_research_transfer import client, BASE
from vastai.api.instances import execute

if __name__ == '__main__':
    try:
        result = execute(client(), 63635990, 'du -sh /showdown_s6; ls -la /showdown_s6/six4685/checkpoint; ls -la /showdown_s6/six2580')
        (BASE/'volume_progress_probe.txt').write_text(str(result))
        print(result)
    except Exception as exc:
        print(json.dumps({'unavailable': type(exc).__name__}))
