"""CPU-only bound on extra exact integration available in saved opening rows."""
import json,os
import torch
from scripts.pbs_six_frontier_study import OUT,SOURCE,atomic
from scripts.pbs_checkpoint_policy import CheckpointOpening

def main():
    os.nice(10);torch.set_num_threads(2);result=[]
    for tag,path in (('p6',SOURCE),('refit200',OUT/'branches/warm_refit/policy_2780')):
        opening=CheckpointOpening.load(path,cached_chunks=1)
        for panel in ('N0','N2'):
            forced=int(panel[1:])
            for seat in (0,1):
                folder=OUT/f'exact/{tag}/{panel}/p{seat}'
                rows=torch.load(folder/'frontier.pt',map_location='cpu',weights_only=False)
                meta=json.loads((folder/'complete.json').read_text());mass={};count={}
                for r in rows:
                    h=r['history'];actor=h.bit_count()%2
                    safe=(h.bit_length()==69 or (opening.covers(h) if actor==seat else
                        h.bit_count()//2<forced or all(opening.covers(h|(1<<a)) for a in range(h.bit_length(),69))))
                    reason=('outside_saved_opening' if not safe else 'small_mass' if r['mass']<meta['min_mass'] else
                            'depth_cap' if h.bit_count()>=meta['max_ply'] else 'time_cap')
                    mass[reason]=mass.get(reason,0)+r['mass'];count[reason]=count.get(reason,0)+1
                result.append(dict(policy=tag,panel=panel,seat=seat,mass=mass,count=count,
                    total=sum(mass.values()),saved_tail=meta['tail_mass']))
                assert abs(sum(mass.values())-meta['tail_mass'])<1e-10
        del opening
    atomic(OUT/'prefix_coverage.json',dict(rows=result,
        note='Exact unexpanded mass by stop reason. Depth-cap mass is an upper bound on additional integrable probability, not a measured variance gain.'))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
