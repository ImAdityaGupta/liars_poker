"""Exercise the fixed-topology production CLI, publication and direct resume."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import torch
from scripts.pbs_six_common import OUT,atomic,sha
from scripts.pbs_upper_trace import UpperTrace
from scripts.pbs_stream_engine import partition_batches,uniform_counts
from scripts.pbs_combinatorial_tree import CombinatorialTree
from scripts.pbs_fixed_topology import load_topology,remap_topology


def main():
    folder=Path(tempfile.mkdtemp(prefix='fixed_runner_gate_',dir=OUT))
    source=folder/'source';source.mkdir();run=folder/'run';run.mkdir()
    torch.manual_seed(130);h,k=32,12
    d=torch.rand(h,h);d=(d+d.T)/2;d/=d.sum()
    truth=(torch.rand(h,h,k)>.5).float();truth=torch.maximum(truth,truth.transpose(0,1))
    env=dict(d=d,truth=truth,hand_counts=torch.zeros(h,6,dtype=torch.long),experts=torch.rand(k,2,2,h,h)*2-1)
    torch.save(env,run/'environment.pt')
    atomic(run/'environment.json',dict(claims=k,hands=h,sha256=sha(run/'environment.pt'),matrix_sha256='test_frozen_model'))
    plans=partition_batches(k,180,3);items=[]
    for pi,p in enumerate(plans[:3]):
        tree=CombinatorialTree(k,p['second'],0,'cpu',4);node=int(tree.boundary[0])
        history=p['histories'][0]|(tree.masks[node]<<(p['second']+1))
        items.append(dict(plan=999,batch=999,leaf=0,last=int(tree.lasts[node]),history=str(history)))
    writer=UpperTrace(source,dict(claims=k),create=True);writer.commit_growth(0,items)
    loaded,signature,_=load_topology(source);mapped=remap_topology(plans,loaded)
    assert [v['plan'] for v in mapped]==list(range(len(mapped)))
    edges=sum(sum(uniform_counts(k-int(item['last'])-1,2)[2]) for item in items)
    command=[sys.executable,'-u','-m','scripts.run_pbs_uniform_six','--tag',str(run.relative_to(OUT)),
             '--claims',str(k),'--fixed-topology',str(source),'--extra-edges',str(edges),'--growth-stages','0',
             '--updates','3','--target-nodes','180','--max-batch','3','--host-gib','4','--pool-gib','4',
             '--raw-children','--raw-child-limit',str(2**30),'--fast-storage','--fast-children','--fast-readonly',
             '--fast-paths','--child-pages','--resident-averages','--fused-pack','--fast-cf','--global-children',
             '--stable-children','--merge-children','--fast-calls','--checkpoint-every','2','--checkpoint-seconds','3000']
    for label,extra in [('fresh',[]),('resume',['--resume','--target-final-updates','4'])]:
        with (folder/f'{label}.log').open('w') as log:
            subprocess.run(command+extra,stdout=log,stderr=subprocess.STDOUT,check=True)
    trace=json.loads((run/'trace.json').read_text());status=json.loads((run/'status.json').read_text())
    rows=[json.loads(line) for line in (run/'training.jsonl').read_text().splitlines()]
    assert all(row['stage']=='final_cfr' and row['fixed_topology'] for row in rows)
    assert trace['growth_complete'] and len(trace['growth'])==1 and trace['growth'][0]['iteration']==0
    assert len(trace['records'])==4 and status['update']==4 and (run/'policy_4/policy.json').exists()
    assert trace['identity']['fixed_topology_sha256']==signature
    result=dict(passed=True,updates=4,selection_updates=0,extra_edges=edges,folder=str(folder),
                gates=['fixed_topology_remap','fresh_cli','checkpoint_save','resume_cli','policy_publication'])
    atomic(OUT/'fixed_production_gate.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
