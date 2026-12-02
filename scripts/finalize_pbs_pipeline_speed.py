"""Record the measured execution choice after full-tree and restart gates."""
import argparse
import json
from scripts.pbs_six_common import OUT,atomic


def main(a):
    names=['pipeline_grown_transport_v1_comparison.json',
           'global_children_stable_h246.json','global_stable_recovery_h246.json',
           f'{a.candidate}_comparison.json',f'{a.capacity}/complete.json']
    if a.predecode:names.append('predecode_parity.json')
    for name in names:
        r=json.loads((OUT/name).read_text())
        if not r.get('passed'):raise RuntimeError(f'Missing successful gate: {name}')
    benchmark=json.loads((OUT/a.candidate/'complete.json').read_text())
    capacity=json.loads((OUT/a.capacity/'complete.json').read_text())
    if capacity['extra_edges']<9999000:raise RuntimeError('Final10M capacity not exercised')
    for r in (benchmark,capacity):
        flags=r['flags']
        for flag in ('paths','pages','resident','fused_pack','fast_cf','global_children','stable_children','merge_children'):
            if not flags[flag]:raise RuntimeError(f'Configuration mismatch: {flag}')
        if bool(flags.get('predecode',False))!=a.predecode:raise RuntimeError('Predecode gate mismatch')
        if flags.get('paired') or flags.get('async_slots'):raise RuntimeError('Untested production storage choice')
    flags=['--fast-paths','--child-pages','--resident-averages','--fused-pack','--fast-cf',
           '--global-children','--stable-children','--merge-children']
    if a.predecode:flags.append('--predecode')
    result=dict(passed=True,gates=names,flags=flags,benchmark=benchmark,capacity=capacity,
        numerical_kernel='fixed_tf32x3_v1 for future child updates; recorded legacy kernels retained for previous updates',
        preserved_update=182,reference_seconds=43.8053,
        note='Fresh-state full-topology benchmarks. Live trained-state timing must be observed after recovery.')
    atomic(OUT/'pipeline_speed_decision.json',result)
    print(json.dumps(dict(flags=flags,matched_seconds=benchmark['median_last3'],
                         final10m_seconds=capacity['median_last3'],gates=names)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidate',required=True);p.add_argument('--capacity',required=True)
    p.add_argument('--predecode',action='store_true');main(p.parse_args())
