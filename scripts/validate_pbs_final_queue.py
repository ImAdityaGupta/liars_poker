"""Final release gate; compact receipt survives later VM retirement."""
import compileall
import shutil
from scripts.pbs_continuation_study import ROOT,OUT,read,atomic,sha
from scripts.queue_pbs_continuation_games import schedule

def main():
    gates=['small','persistence','handoffs','export','large_dense','large_game','build_pipeline','evaluation_pipeline','growth_recovery','match_reporting']
    results={g:read(OUT/f'final_checks/{g}.json') for g in gates}
    assert all(v.get('passed') for v in results.values()),[k for k,v in results.items() if not v.get('passed')]
    jobs=schedule();labels=[j['label'] for j in jobs]
    assert len(set(labels))==len(labels)
    assert labels.index('final_select')<labels.index('final_build')<labels.index('final_attack_16')
    assert labels[-1]=='final_report'
    files={ROOT/f"scripts/{j['module']}.py" for j in jobs}
    files.update(ROOT/'scripts'/n for n in ['queue_pbs_continuation_games.py','pbs_final_engine.py',
        'pbs_continuation_game_engine.py','pbs_large_choice.py','pbs_large_tree.py','pbs_large_search.py',
        'pbs_regularized_gadget.py','pbs_sog_committed.py','pbs_large_growth.py','pbs_continuation_process.py'])
    for p in files:assert p.exists() and compileall.compile_file(str(p),quiet=1)
    free=shutil.disk_usage(OUT).free/2**30;assert free>=10,free
    result=dict(passed=True,gates=results,code={str(p.relative_to(ROOT)):sha(p) for p in sorted(files)},
        jobs=jobs,free_gib=free,checkpoint_export_reserve_gib=8)
    atomic(OUT/'final_checks/ready.json',result)
    print(dict(passed=True,jobs=len(jobs),free_gib=free,gates=gates),flush=True)

if __name__=='__main__':main()
