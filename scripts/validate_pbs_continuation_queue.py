"""Record completed gates and the exact production recipe before launch."""
import shutil
import time
from scripts.pbs_continuation_study import ROOT,OUT,read,atomic,sha

def main():
    checks=read(OUT/'checks.json');assert checks.get('passed')
    for n in (0,2):
        score=read(OUT/f'smoke/game/n{n}/result.json')
        assert score['complete'] and all(score['scores'].values())
    precision=read(OUT/'smoke/game/precision/result.json');assert precision['method']=='exact_opening_call_residual'
    for arm in ('dense','game'):
        fit=read(OUT/f'fit128/{arm}/group_26_complete.json')
        assert fit['steps']>=(512 if arm=='game' else 256)
    for name in ('benchmark','teacher_benchmark','fit_benchmark'):assert read(OUT/f'{name}.json')
    free=shutil.disk_usage(OUT).free/2**30;assert free>6.5,(free,'Insufficient headroom for four compressed plans')
    files=['pbs_continuation_game_engine.py','pbs_grouped_continuation_fit.py','collect_pbs_continuation_games.py',
           'fit_pbs_continuation_games.py','run_pbs_continuation_policy.py','precision_pbs_continuation_games.py','queue_pbs_continuation_games.py']
    result=dict(passed=True,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),free_gib=free,
        checks=checks,opening=read(OUT/'benchmark.json'),teacher=read(OUT/'teacher_benchmark.json'),fitting=read(OUT/'fit_benchmark.json'),
        teacher_stability=read(OUT/'data/c26/stability.json'),
        policy_smoke='Full million-edge opening; export/reload; later gadget resolves; N0/N2 both seats; exact-opening replay',
        fit_smoke='Independent labels; both fitted arms; game optimizer/RNG checkpoint resumed',
        code={name:sha(ROOT/'scripts'/name) for name in files})
    atomic(OUT/'smoke_complete.json',result);print({'passed':True,'free_gib':free})

if __name__=='__main__':main()
