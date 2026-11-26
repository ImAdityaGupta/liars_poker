"""One-shot checkpoint hook, executed by the paused worker's main interpreter.

Only records CPU tensor addresses and small metadata. The supervising process
copies tensor bytes while this worker remains stopped; no CUDA state is changed.
"""
import gc
import json
import os
from pathlib import Path
import signal
import time
import types
import torch

out = Path('artifacts/pbs_own_d1_20261119/preserved_openings')
out.mkdir(parents=True, exist_ok=True)
receipt = dict(pid=os.getpid(), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), banks={})
try:
    for obj in gc.get_objects():
        if not isinstance(obj, types.GeneratorType) or obj.gi_code.co_name != 'target':
            continue
        if not obj.gi_code.co_filename.endswith('run_pbs_general_d1.py') or obj.gi_frame is None:
            continue
        local = obj.gi_frame.f_locals
        if 'bank' not in local:
            continue
        tag, bank = local['tag'], local['bank']
        folder = out/tag
        folder.mkdir(exist_ok=True)
        arrays = {}
        for name in ('mean', 'sampled', 'belief'):
            a = getattr(bank, name)
            assert a.device.type == 'cpu' and a.is_contiguous() and a.dtype == torch.float32
            arrays[name] = dict(address=a.data_ptr(), shape=list(a.shape), bytes=a.numel()*a.element_size(), dtype='float32')
        torch.save(dict(topology=bank.topology, edges=bank.edges, seconds=bank.seconds,
                        raw_beliefs=bank.raw_beliefs, draws=local['ds'], identity=local['identity']), folder/'metadata.pt')
        # Save encountered PBS inputs for representative query benchmarks.
        populations = local.get('attackers', [])
        inputs = []
        for attacker in populations:
            pop = attacker.population
            for (root, particle), (x,y,own) in pop.states.items():
                if root:
                    plan = pop.plans.get((root, particle))
                    inputs.append(dict(root=root, particle=particle, seat=pop.seat,
                        x=x,y=y,own=own,extensions=None if plan is None else plan[1]))
        torch.save(inputs, folder/'query_inputs.pt')
        receipt['banks'][tag] = arrays
    assert set(receipt['banks']) == {'HALF0','GSG','A011'}, receipt['banks'].keys()
except Exception as exc:
    import traceback
    receipt['error'] = repr(exc)
    receipt['traceback'] = traceback.format_exc()
finally:
    temp=out/'live_addresses.tmp'; temp.write_text(json.dumps(receipt,indent=2));temp.replace(out/'live_addresses.json')
    os.kill(os.getpid(), signal.SIGSTOP)
