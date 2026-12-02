"""Read-only hardware/price comparison; never rents or changes instances."""
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

FIELDS = ('id', 'gpu_name', 'num_gpus', 'gpu_ram', 'dph_total', 'dph_base',
          'dph_storage', 'disk_space', 'cpu_ram', 'cpu_cores_effective',
          'pcie_bw', 'pci_gen', 'gpu_lanes', 'reliability2', 'verified')

def query(args):
    p = subprocess.run([shutil.which('vastai'), *args, '--raw'],
                       capture_output=True, text=True, timeout=100, check=True)
    data = json.loads(p.stdout)
    if isinstance(data, dict):
        data = data.get('offers', data.get('instances', [data]))
    return [{k: item.get(k) for k in FIELDS} for item in data]

def main():
    common = ('num_gpus=1 cpu_ram>=170 cpu_cores_effective>=16 '
              'rentable=true rented=false reliability>=0.98 ')
    jobs = {
        'instances': ['show', 'instances'],
        '5090': ['search', 'offers', common + 'gpu_name=RTX_5090',
                 '--storage', '150', '--limit', '10', '--order', 'dph_total'],
        '80_to_128GB': ['search', 'offers', common + 'gpu_ram>=80 gpu_ram<=128',
                 '--storage', '150', '--limit', '40', '--order', 'dph_total'],
        'over_128GB': ['search', 'offers', common + 'gpu_ram>128',
                 '--storage', '150', '--limit', '10', '--order', 'dph_total'],
    }
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {k: pool.submit(query, v) for k, v in jobs.items()}
        result = {k: f.result() for k, f in futures.items()}
    result['instances'] = [r for r in result['instances'] if r['id'] == 61054688]
    path = Path('artifacts/pbs_uniform_six_20261129/pipeline_results/gpu_offers_readonly.json')
    path.write_text(json.dumps({'utc': datetime.now(timezone.utc).isoformat(),
                               'storage_gb': 150, 'results': result}, indent=2))
    for key, rows in result.items():
        print(key)
        counts = {}
        for row in rows:
            name = row['gpu_name']
            counts[name] = counts.get(name, 0) + 1
            if counts[name] <= 2:
                print(json.dumps(row))

if __name__ == '__main__':
    main()
