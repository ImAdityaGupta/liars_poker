"""Short real-GPU check of fitting, damped export, skipped eval and resume."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def main(a):
    out=LAB/a.tag;out.mkdir(exist_ok=True)
    assert not (out/'checkpoint.pt').exists(),'Use a fresh smoke tag'
    command=[sys.executable,'-u','scripts/run_pbs_sog_matrix_cycles.py','--tag',a.tag,
        '--games','2','--labels','32','--fit-steps','8','--batch','4','--mixed-span','8',
        '--teacher-updates','16','--teacher-max-updates','32','--teacher-gap','0.01',
        '--teacher-extra-edges','4096','--opening-updates','32','--updates','16',
        '--relative-teachers','--matrix-step','0.5','--eval-every','2','--d1-games','2']
    begin=time.perf_counter()
    with (out/'smoke.log').open('a') as stream:
        subprocess.run(command+['--from-checkpoint',a.source,'--cycles','2'],cwd=ROOT,
            stdout=stream,stderr=stream,check=True)
        events=rows(out/'events.jsonl')
        skipped=[r for r in events if r['stage']=='evaluation_skipped']
        assert skipped,'Expected one intentionally unevaluated saved boundary'
        subprocess.run(command+['--resume','--cycles','1'],cwd=ROOT,
            stdout=stream,stderr=stream,check=True)
    events=rows(out/'events.jsonl');evaluations=rows(out/'evaluations.jsonl')
    cycles=[r['cycle'] for r in events if r['stage']=='cycle_complete']
    assert len(cycles)==3 and cycles==list(range(cycles[0],cycles[0]+3))
    assert len([r for r in events if r['stage']=='damped_fit'])==3
    assert {r['round'] for r in evaluations}=={cycles[0],cycles[-1]}
    assert events[-1]['stage']=='complete'
    result=dict(passed=True,cycles=cycles,skipped=skipped[0]['cycle'],
        evaluated=[r['round'] for r in evaluations],seconds=time.perf_counter()-begin,
        note='Tiny-budget plumbing check; scores do not measure candidate strength')
    (out/'smoke_result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='matrix_recipe_resume_smoke')
    p.add_argument('--source',default='matrix_cycles_repeat/checkpoint.pt')
    main(p.parse_args())
