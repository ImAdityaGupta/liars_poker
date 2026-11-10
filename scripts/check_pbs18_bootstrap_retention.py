"""Cheap fitting-only fallback: preserve incumbent predictions on older PBSs."""
import json,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs18_core import Tree,game18
from scripts.pbs18_value_v2 import load_value_model
from scripts.pbs18_search_audit import block_policy
from scripts.run_pbs18_bootstrap import concatenate,KEYS
from scripts.run_pbs18_iterative import save


def main():
    torch.set_num_threads(1);torch.manual_seed(8618);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    root=Path('artifacts/pbs18_20261103/bootstrap_depth4')
    records=json.loads((root/'summary.json').read_text());initial=records[0]['incumbent_gap_percent']
    source=records[-1]['selected_model'];incumbent=records[-1]['gap_percent']
    out=root/'retention_check';out.mkdir(exist_ok=True)
    if (out/'result.json').exists():return
    if initial-incumbent>=.1:
        (out/'result.json').write_text(json.dumps(dict(skipped=True,reason='Bootstrap improved by at least 0.1 percentage points',selected_model=source),indent=2));return
    d,t,c=game18('cuda');net=load_value_model(source,d,t,c)
    old=torch.load('artifacts/pbs18_20261103/iterative/training03.pt',weights_only=True)
    ids=((old['last']>=3)&(old['last']<11)).nonzero().flatten()
    ids=ids[torch.randperm(len(ids))[:8192]]
    pseudo={k:old[k][ids].clone() for k in KEYS}
    with torch.no_grad():
        for start in range(0,len(ids),2048):
            z={k:v[start:start+2048].cuda() for k,v in pseudo.items()}
            pred=net(z['last'],z['x'],z['y'],z['actor'])
            for seat in (0,1):pseudo['v'+str(seat)][start:start+2048]=pred[seat].cpu()
    pseudo['gap'].fill_(-1)  # Predictions, never exact teacher labels.
    last=root/f'round{len(records):02d}'
    current=torch.load(last/'targets.pt',weights_only=True)
    training=torch.load(last/'training.pt',weights_only=True)
    retained={k:v[:-len(current['x'])] for k,v in training.items()}
    data=concatenate([retained,pseudo,current]);save(out/'training.pt',data)
    save(out/'prediction_anchors.pt',pseudo)
    fresh_start=len(retained['x'])+len(pseudo['x'])
    print(json.dumps(dict(kind='retention_check',incumbent=incumbent,prediction_anchors=len(pseudo['x']),fresh_states=len(current['x']))),flush=True)
    subprocess.run([sys.executable,'-u','scripts/train_pbs18_value_v2.py',
        '--out',str(out/'fit'),'--data',str(out/'training.pt'),'--initialize',source,
        '--steps','1000','--check','250','--lr','.00003','--fresh-start',str(fresh_start),
        '--select-depth','4'],check=True)
    candidate=str(out/'fit/model.pt');net=load_value_model(candidate,d,t,c)
    tree=Tree(d,t,-1,0);x=d.new_full((1,10),.1)
    p=block_policy(tree,net,x,x,updates=256,depth=4,exact_tail=4,mode='average',batch=8192,max_local_nodes=150000)
    ev=tree.evaluate(p,x,x);score={k:float(ev[k][0]) for k in ('gap_percent','p1_win','p2_win')}
    result=dict(source_model=source,candidate_model=candidate,incumbent_gap_percent=incumbent,
        selected_model=candidate if score['gap_percent']<incumbent-1e-4 else source,
        **score,method='Lower LR, early fitting checkpoints, incumbent-prediction replay; no new labels')
    save(out/'policy.pt',dict(policy=p.cpu(),result=score))
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
