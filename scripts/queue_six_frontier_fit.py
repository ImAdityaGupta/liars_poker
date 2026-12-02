"""Durable sequential continuation of the authorized overnight data study."""
import os,sys,json,time,subprocess,fcntl
from pathlib import Path
from datetime import datetime,timezone
import shutil
from scripts.pbs_six_frontier_study import ROOT,OUT,atomic

def workers():
    result=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:c=p.read_bytes().split(b'\0')
        except OSError:continue
        if b'scripts.label_six_frontier' in c and b'label' in c:result.append(int(p.parent.name))
    return result

DEADLINE=datetime(2026,12,1,13,45,tzinfo=timezone.utc).timestamp()

def run(module,args,name,timeout=3600,cwd=ROOT):
    command=[sys.executable,'-m',module,*args]
    atomic(OUT/'queue.json',dict(stage=name,command=command,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    with (OUT/f'queue_{name}.log').open('ab') as f:
        result=subprocess.run(command,cwd=cwd,env=dict(os.environ,LD_LIBRARY_PATH='/usr/lib/x86_64-linux-gnu'),
            stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
    if result.returncode:raise RuntimeError(f'{name} failed with exit {result.returncode}; saved results retained')

def main():
    with (OUT/'queue.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for attempt in range(3):
            while workers():
                atomic(OUT/'queue.json',dict(stage='waiting_for_labels',workers=workers(),
                    next=['audit','warm_fit','fresh_fit','originals_fit','select_bank',
                          'N2_topup64','N0_topup64','optional_200_update_branch','branch_evaluation']))
                time.sleep(30)
            p=OUT/'labels/e65536_u512/complete.json'
            done=json.loads(p.read_text()) if p.exists() else {}
            if done.get('input_file','').endswith('inputs_expanded.pt'):break
            run('scripts.label_six_frontier',['label','--edges','65536','--updates','512','--batch','16',
                '--inputs',str(OUT/'inputs_expanded.pt'),'--reuse'],f'label_retry{attempt}',timeout=18000)
        else:raise RuntimeError('Expanded labels did not complete')
        run('scripts.audit_six_frontier_labels',[],'label_audit',600)
        for kind in ('warm','fresh'):
            run('scripts.fit_six_frontier',['--edges','65536','--updates','512','--steps','8000','--kind',kind],f'fit_{kind}',3600)
        run('scripts.fit_six_frontier',['--edges','65536','--updates','512','--steps','8000','--kind','warm',
            '--original-only','--fit-tag','originals'], 'fit_originals',3600)
        run('scripts.select_six_frontier_fit',[],'select_bank',600)
        atomic(OUT/'fits_ready.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        for panel in ('N2','N0'):
            run('scripts.exact_six_frontier',['score','--panel',panel,'--games','64','--prefix-tag','p6'],f'{panel}_64',5400)
        selected=json.loads((OUT/'matrix_selection.json').read_text())['selected']
        gate=dict(validation_reduction_percent=selected['reduction_percent'],
            changed_claims=selected['changed_claims'],remaining_hours=(DEADLINE-time.time())/3600,
            disk_free_gib=shutil.disk_usage(OUT).free/2**30)
        gate['proceed']=(gate['validation_reduction_percent']>=1 and bool(gate['changed_claims'])
            and gate['remaining_hours']>=2.5 and gate['disk_free_gib']>=150)
        atomic(OUT/'branch_gate.json',gate)
        if gate['proceed']:
            branch=OUT/'branches/warm_refit'
            if not (branch/'complete.json').exists():
                run('scripts.branch_six_frontier',[selected['model'],'--updates','200',
                    '--publish-every','100','--tag','warm_refit'],'branch200',10800,cwd=OUT/'runtime')
            if not (branch/'complete.json').exists():
                raise RuntimeError('Branch paused before completion; inspect its preserved publication and pressure report')
            source=branch/'policy_2780'
            common=['--source',str(source),'--tag','refit200','--prefix-tag','refit200']
            for panel in ('source2580','N2','N0'):
                run('scripts.exact_six_frontier',['integrate','--panel',panel,'--seconds','60',
                    '--max-ply','6',*common],f'refit200_{panel}_prefix',600)
                run('scripts.exact_six_frontier',['score','--panel',panel,'--games','32',*common],
                    f'refit200_{panel}_32',5400)
            if DEADLINE-time.time()>1800:
                run('scripts.exact_six_frontier',['score','--panel','N2','--games','64',*common],
                    'refit200_N2_64',5400)
        atomic(OUT/'queue.json',dict(stage='overnight_study_complete',branch_gate=gate,
            utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))

if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        atomic(OUT/'queue.json',dict(stage='failed',traceback=traceback.format_exc()));raise
