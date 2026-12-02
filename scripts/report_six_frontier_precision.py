"""Audit estimator variance on the same completed conditional trajectories."""
from pathlib import Path
import json,math
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'artifacts/pbs_six_frontier_20261201/reports'

def main():
    reports=[]
    for path in DATA.glob('exact/*/*/p*/score.json'):
        score=json.loads(path.read_text());n=score['n']
        if n<2:continue
        files=[path.parent/f'records/{i:06d}.json' for i in range(n)]
        if not all(p.exists() for p in files):continue
        rows=[json.loads(p.read_text()) for p in files]
        arrays=dict(terminal=np.array([r['score'] for r in rows]),
            action_control=np.array([r['controlled'] for r in rows]),
            action_and_start_control=np.array([r['controlled']-r['start_baseline'] for r in rows]))
        tail=score['tail_mass'];variance={k:float(v.var(ddof=1)) for k,v in arrays.items()}
        selected=arrays['action_and_start_control']
        half=100*1.96*tail*math.sqrt(variance['action_and_start_control']/n)
        assert abs(half-(score['ci95'][1]-score['ci95'][0])/2)<1e-9
        rng=np.random.default_rng(202612010630)
        boot=selected[rng.integers(n,size=(10000,n))].mean(1)
        estimate=score['exact_terminal_win']+tail*(score['frontier_control_mean']+boot)
        reports.append(dict(panel=path.parent.parent.name,prefix=path.parent.parent.parent.name,
            seat=score['seat'],n=n,variance=variance,ci_half_width_pp=half,
            variance_reduction_vs_terminal=variance['terminal']/max(variance['action_and_start_control'],1e-30),
            variance_reduction_vs_action_only=variance['action_control']/max(variance['action_and_start_control'],1e-30),
            residual_min=float(selected.min()),residual_max=float(selected.max()),
            residual_q05_q50_q95=np.quantile(selected,[.05,.5,.95]).tolist(),
            bootstrap_ci95=(100*np.quantile(estimate,[.025,.975])).tolist(),
            exact_prefix_win_bounds_percent=[100*score['exact_terminal_win'],100*(score['exact_terminal_win']+tail)]))
    result=dict(rows=reports,caveat='Matched-path variance estimates, not equal-walltime comparisons. Bootstrap is a sensitivity check and cannot detect unseen tails.')
    (DATA/'estimator_precision.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
