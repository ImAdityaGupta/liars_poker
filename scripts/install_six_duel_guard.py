"""Install the VM-side transfer-to-evaluation handoff before disconnecting."""
from scripts.manage_six_duel import ROOT,REMOTE,NEW,save
from scripts.manage_six_g0 import rental,connect,command
import json

with connect(rental(NEW)) as c:
    with c.open_sftp() as s:
        s.put(str(ROOT/'scripts/await_six_duel_transfer.py'),REMOTE+'/await_six_duel_transfer.py')
    # nohup launches only this known, bounded read-only transfer observer.
    result=command(c,f'nohup /venv/main/bin/python {REMOTE}/await_six_duel_transfer.py > {REMOTE}/transfer_guard.log 2>&1 < /dev/null & echo $!')
    save('remote_guard.json',dict(pid=int(result.strip()),purpose='launch after verified transfer'))
    print(json.dumps(dict(pid=int(result.strip()))))
