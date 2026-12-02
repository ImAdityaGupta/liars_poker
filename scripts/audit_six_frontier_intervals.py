"""Read-only interval sensitivity audit, using complete IID record prefixes.

Bootstrap is an empirical sensitivity check, not protection from unseen tails.
Uses the standard library to keep memory and CPU needs small.
"""
import json,math,random,statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_six_frontier_20261201'

def quantile(values,p):
    x=sorted(values);u=(len(x)-1)*p;i=int(u);j=min(i+1,len(x)-1)
    return x[i]+(x[j]-x[i])*(u-i)

def main():
    rows=[]
    for prefix in ('p6','refit200'):
        for panel in ('N0','N2','source2580','H152','2x2_50'):
            seats=[];boot_seats=[]
            for seat in (0,1):
                folder=OUT/f'exact/{prefix}/{panel}/p{seat}'
                if not (folder/'score.json').exists():continue
                score=json.loads((folder/'score.json').read_text());n=score['n']
                if n<2:continue
                residual=[]
                for i in range(n):
                    r=json.loads((folder/f'records/{i:06d}.json').read_text())
                    assert r['index']==i
                    residual.append(r['controlled']-r['start_baseline'])
                mean=statistics.mean(residual);sd=statistics.stdev(residual)
                offset=score['exact_terminal_win']+score['tail_mass']*score['frontier_control_mean']
                scale=score['tail_mass']
                rng=random.Random(202612011243+seat*1009)
                boots=[100*(offset+scale*statistics.mean(rng.choices(residual,k=n))) for _ in range(4000)]
                boot_seats.append(boots)
                centered=[x-mean for x in residual];ss=sum(x*x for x in centered)
                half=n//2
                seats.append(dict(seat=seat,n=n,win_percent=score['win_percent'],normal_ci95=score['ci95'],
                    bootstrap_percentile_ci95=[quantile(boots,.025),quantile(boots,.975)],
                    residual_skew=sum(x**3 for x in centered)/n/max(sd**3,1e-30),
                    largest_observation_variance_share=max(x*x for x in centered)/max(ss,1e-30),
                    largest_leave_one_out_change_pp=100*scale*max(abs(x) for x in centered)/(n-1),
                    first_half_percent=100*(offset+scale*statistics.mean(residual[:half])),
                    second_half_percent=100*(offset+scale*statistics.mean(residual[half:]))))
            if not seats:continue
            row=dict(prefix=prefix,panel=panel,seats=seats)
            if len(seats)==2:
                balanced=[(x+y)/2 for x,y in zip(*boot_seats)]
                row['balanced_bootstrap_percentile_ci95']=[quantile(balanced,.025),quantile(balanced,.975)]
            rows.append(row)
    result=dict(rows=rows,bootstrap_replicates=4000,
        note='Supplementary empirical sensitivity check only. Complete contiguous IID prefixes; independent resampling by seat. Does not bound unseen heavy tails, search bias, or attacker weakness. No estimator or policy changes.')
    (OUT/'interval_sensitivity.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))

if __name__=='__main__':main()
