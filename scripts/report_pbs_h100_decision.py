"""Summarize the verified final hardware benchmark without unpacking large state."""
import json
from pathlib import Path
import tarfile


def main():
    folder = Path('artifacts/pbs_uniform_six_20261129/hardware_results/63250496')
    assert json.loads((folder / 'verified.json').read_text())['verified']
    with tarfile.open(folder / 'h100-optimization-results.tar.gz', 'r:gz') as archive:
        def read(name):
            with archive.extractfile('results/' + name) as handle:
                return json.load(handle)
        labels = ('initial', 'direct_calls_resident_children', 'direct_call_control', 'direct_call_repeat', 'combined_best')
        measurements = {label: read(f'h100_full_tuned_v2/{label}.json') for label in labels}
        phases = read('h100_full_tuned_v2/combined_best_phases.json')
        gate = read('h100_fast_calls_gate.json')
    second_seconds = 24.57495
    second_price = 0.961111
    h100_price = 1.747222
    h100_seconds = measurements['combined_best']['median']
    result = dict(
        h100_modes={name: dict(median=row['median'], seconds=[x['seconds'] for x in row['rows']])
                    for name, row in measurements.items()},
        h100_best_phases=phases, numerical_gate=gate,
        second_5090=dict(seconds=second_seconds, hourly=second_price, cost_per_1000=second_seconds*second_price/3.6),
        h100=dict(seconds=h100_seconds, hourly=h100_price, cost_per_1000=h100_seconds*h100_price/3.6),
        h100_cost_parity_seconds=second_seconds*second_price/h100_price,
        h100_speedup=second_seconds/h100_seconds,
        h100_cost_ratio=h100_seconds*h100_price/(second_seconds*second_price),
    )
    (folder / 'decision.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
