"""Upload two isolated export helpers after checking the old VM's live work."""
import json
from pathlib import Path
from scripts.manage_six_g0 import rental,connect,command,ROOT

def main():
    row=rental(63261329)
    assert row['actual_status']=='running','Old VM stopped before export; do not restart implicitly'
    folder=ROOT/'artifacts/pbs_six_duel_20261201';folder.mkdir(exist_ok=True)
    runtime='/root/liars_poker/artifacts/pbs_six_g0_20261201/runtime'
    with connect(row) as c:
        inventory=command(c,'ps -eo pid,args')+'\n'+command(c,'df -h /root/liars_poker')
        (folder/'export_source_processes.txt').write_text(inventory)
        command(c,'mkdir -p '+runtime+'/duel_export/scripts')
        with c.open_sftp() as s:
            for name in ('prepare_six_duel_export.py','start_six_duel_export.py'):
                # Existing evaluation imports neither new module; no loaded code changed.
                s.put(str(ROOT/'scripts'/name),runtime+'/scripts/'+name)
        result=json.loads(command(c,f'cd {runtime} && /venv/main/bin/python -m scripts.start_six_duel_export'))
        (folder/'export_launch.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
