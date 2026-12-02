"""Read verified second5090 kernel timings and gates from the small archive."""
import json
from pathlib import Path
import tarfile


def main():
    folder = Path('artifacts/pbs_uniform_six_20261129/hardware_results/63232151/kernel_port')
    assert json.loads((folder/'verified.json').read_text())['verified']
    with tarfile.open(folder/'5090-kernel-results.tar.gz') as archive:
        def read(name):
            with archive.extractfile(name) as handle:
                return json.load(handle)
        labels = ('initial','direct_calls','direct_calls_async2','old_control','direct_repeat')
        timings = {label: read(f'second5090_kernel_v1/{label}.json') for label in labels}
        gates = dict(calls=read('h100_fast_calls_gate.json'),recapture=read('h100_recapture_gate/complete.json'))
    best = min(('direct_calls','direct_calls_async2','direct_repeat'),key=lambda label:timings[label]['median'])
    result = dict(timings=timings, gates=gates, best_mode=best,
        best_seconds=timings[best]['median'],
        cost_per_1000=timings[best]['median']*0.961111/3.6,
        baseline_seconds=timings['initial']['median'],
        time_reduction=1-timings[best]['median']/timings['initial']['median'])
    (folder/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(modes={k:v['median'] for k,v in timings.items()},best=best,
        seconds=result['best_seconds'],cost_per_1000=result['cost_per_1000'],time_reduction=result['time_reduction'],gates=gates),indent=2))


if __name__=='__main__':
    main()
