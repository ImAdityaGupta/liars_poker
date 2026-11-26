"""Fetch this finite report as policies complete; no checkpoints or models.

This laptop helper never runs search and never changes remote training state.
Downloads are hash checked and extraction is limited to the analysis files.
"""
import hashlib,json,subprocess,tarfile,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_opening_comparison_20261113'
KEY=Path.home()/'.ssh/arena_key'
HOST='root@175.155.64.241';PORT='19239'
REMOTE='artifacts/pbs_opening_comparison_20261113'
MD='docs/experiments/showdown_rank6/2026-11-13_15-15-00_5v5_opening_policy_comparison.md'
FIG='docs/figures/pbs55_opening_comparison_20261113.png'
FIG_HANDS='docs/figures/pbs55_opening_comparison_20261113_hands.png'
SSH=['ssh','-i',str(KEY),'-o','BatchMode=yes','-o','ConnectTimeout=15','-p',PORT,HOST]


def remote(command):
    return subprocess.run(SSH+['cd /root/liars_poker && '+command],capture_output=True,text=True,check=True,timeout=60).stdout


def fetch():
    members=[REMOTE,MD,FIG,FIG_HANDS]
    archive='/root/pbs_opening_report_download.tar.gz'
    digest=remote('tar -czf '+archive+' '+' '.join(members)+' && sha256sum '+archive).split()[0]
    local=OUT/'download.tar.gz'
    subprocess.run(['scp','-i',str(KEY),'-o','BatchMode=yes','-o','ConnectTimeout=15','-P',PORT,
                    HOST+':'+archive,str(local)],check=True,timeout=120,capture_output=True)
    actual=hashlib.sha256(local.read_bytes()).hexdigest()
    assert actual==digest,(actual,digest)
    with tarfile.open(local,'r:gz') as src:
        for member in src:
            if member.isdir():continue
            assert member.isfile() and member.size<20*2**20,member.name
            assert member.name.startswith(REMOTE+'/') or member.name in (MD,FIG,FIG_HANDS),member.name
            target=(ROOT/member.name).resolve();target.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(src.extractfile(member).read())
    status=json.loads((OUT/'supervisor.json').read_text())
    receipt=dict(sha256=actual,bytes=local.stat().st_size,supervisor=status,
                 utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    (OUT/'download_receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)
    if status['kind']=='training_resumed' and status.get('complete'):
        path=ROOT/'docs/experiments/README.md';text=path.read_text(encoding='utf-8')
        lines=text.splitlines()
        for i,line in enumerate(lines):
            if line.startswith('**13 November: [Opening behaviour: hybrids versus search]'):
                lines[i]='**13 November: [Opening behaviour: hybrids versus search](showdown_rank6/2026-11-13_15-15-00_5v5_opening_policy_comparison.md).** Complete: exact first-action distributions for H074/H152/L030/A011/B005 over all 246 hands. Category shares, individual claims, concrete hand examples and the historical 4v4 comparison. Compact tables and verified report downloaded; A training resumed, B uninterrupted.'
                break
        path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return status


def main():
    OUT.mkdir(parents=True,exist_ok=True);last=None;errors=0
    deadline=time.monotonic()+3*3600
    while time.monotonic()<deadline:
        try:
            state=json.loads(remote('cat '+REMOTE+'/supervisor.json'))
            count=int(remote('find '+REMOTE+' -maxdepth 1 -name "*_manifest.json" | wc -l').strip())
            terminal=state['kind'] in ('training_resumed','resume_failed')
            token=(count,state['kind'])
            if count>=3 and token!=last:
                fetch();last=token
            if terminal:return
            errors=0
        except Exception as error:
            errors+=1;print(type(error).__name__+': '+str(error),flush=True)
            if errors>=10:raise
        time.sleep(60)
    raise TimeoutError('Opening report not complete after three hours')


if __name__=='__main__':main()
