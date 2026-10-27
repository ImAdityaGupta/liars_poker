"""Finish the authorized cheap-5090 acceptance test after provider startup.

No rentals or deletions. The original trainer is used only to copy frozen inputs.
"""
import concurrent.futures
import json
from pathlib import Path
import subprocess
import time
from cfr69_machine_benchmark_vast import call,rows

TARGET=57859537
ROOT=Path('artifacts/cfr69_machine_bench_20261026/value5090')
KEY=str(Path.home()/'.ssh/arena_key')
HASH='c3b5229ffc2cc2e1d3e0e9f0e3b6e27fa470d33669738c2aa78b42ffe3b968d8'
ROOT.mkdir(parents=True,exist_ok=True)
started=time.time()

def status(stage,**data):
    value=dict(instance=TARGET,stage=stage,elapsed=time.time()-started,**data)
    (ROOT/'status.json').write_text(json.dumps(value,indent=2))
    print(json.dumps(value),flush=True)

def run(args,timeout=600):
    return subprocess.check_output(args,text=True,timeout=timeout)

def ssh(host,port,command,timeout=600):
    return run(['ssh','-i',KEY,'-o','BatchMode=yes','-o','ConnectTimeout=15',
                '-o','StrictHostKeyChecking=accept-new','-p',str(port),
                'root@'+host,command],timeout)

try:
    while True:
        row=next(r for r in rows(call('show','instances')) if int(r['id'])==TARGET)
        ports=(row.get('ports') or {}).get('22/tcp') or []
        status('provider_startup',provider=row.get('status_msg'))
        if row.get('actual_status')=='running' and ports:
            host=row['public_ipaddr'];port=int(ports[0]['HostPort']);break
        if time.time()-started>1800:raise TimeoutError('Provider startup exceeded 30 minutes')
        time.sleep(20)
    status('transfer',host=host,port=port)
    # Confirm this is an idle new worker before deploying code.
    processes=ssh(host,port,'pgrep -af benchmark_cfr69_machine.py || true')
    if '/venv/main/bin/python' in processes:raise RuntimeError('Worker already has a benchmark process')
    ssh(host,port,'mkdir -p /root/liars_poker')
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        copies=[pool.submit(run,['scp','-i',KEY,'-P',str(port),
             'artifacts/cfr69_machine_bench_20261026/code.tgz',f'root@{host}:/root/cfr69_bench_code.tgz']),
          pool.submit(ssh,'175.155.64.241',19239,
             'scp -i /root/.ssh/cfr69_benchmark_publish -o BatchMode=yes -o StrictHostKeyChecking=accept-new '
             f'-P {port} /root/liars_poker/artifacts/cfr69_machine_benchmark_inputs.tar.zst '
             f'root@{host}:/root/cfr69_machine_benchmark_inputs.tar.zst')]
        for future in copies:future.result()
    digest=ssh(host,port,'sha256sum /root/cfr69_machine_benchmark_inputs.tar.zst').split()[0]
    if digest!=HASH:raise RuntimeError('Input archive checksum mismatch')
    status('setup',host=host,port=port)
    ssh(host,port,'cd /root/liars_poker && tar -xzf /root/cfr69_bench_code.tgz && '
        'tar --zstd -xf /root/cfr69_machine_benchmark_inputs.tar.zst && '
        'bash scripts/setup_cfr69_machine_benchmark.sh 5090-value 0.5616666667')
    run(['scp','-i',KEY,'-P',str(port),'scripts/collect_cfr69_machine_benchmark.py',f'root@{host}:/root/liars_poker/scripts/'])
    bench_start=time.time()
    while True:
        remote=json.loads(ssh(host,port,'cat /root/liars_poker/artifacts/cfr69_machine_benchmark/status.json'))
        status('benchmark',host=host,port=port,benchmark=remote.get('stage'),state=remote['status'])
        if remote['status']=='failed':raise RuntimeError(remote.get('error','Benchmark failed'))
        if remote['status']=='complete':break
        if time.time()-bench_start>900:raise TimeoutError('Benchmark exceeded 15 minutes; inspect worker')
        time.sleep(15)
    ssh(host,port,'cd /root/liars_poker && /venv/main/bin/python scripts/collect_cfr69_machine_benchmark.py')
    for name in ('records.tar.gz','complete.json','matched_window_2048.json'):
        run(['scp','-i',KEY,'-P',str(port),f'root@{host}:/root/liars_poker/artifacts/cfr69_machine_benchmark/{name}',str(ROOT/name)])
    status('complete',host=host,port=port)
except BaseException as exc:
    status('failed',error=str(exc));raise
