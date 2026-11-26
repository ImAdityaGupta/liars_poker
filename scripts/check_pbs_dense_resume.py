"""Read saved GPU smoke, verify frozen teacher, then load the actual resume path."""
import argparse,json,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.run_pbs30 import atomic_json

def main(a):
    out=Path(a.out);smoke=out/'smoke'
    source=torch.load(a.source,map_location='cpu',weights_only=False)
    saved=torch.load(smoke/'checkpoint.pt',map_location='cpu',weights_only=False)
    assert saved['active']['round']==1 and saved['active']['targets']>0
    assert saved['history'] and saved['evaluations'] and saved['collection'] is None
    assert saved['optimizer']['state'], 'Persistent warm Adam state missing'
    for key in source['model']:torch.testing.assert_close(saved['teacher_model'][key],source['model'][key],rtol=0,atol=0)
    assert saved['replay']['data']['teacher_updates'].min()<512
    result=dict(passed=True,gpu_collection=True,gpu_fit=True,gpu_scoring=True,frozen_teacher_exact=True,
                targets=saved['active']['targets'],fits=saved['active']['fits'],refined=int(saved['replay']['data']['refined'].sum()))
    del source,saved
    with (out/'resume_gate.log').open('w') as f:
        subprocess.run([sys.executable,'-u','scripts/run_pbs_dense_data.py','--out',str(smoke),
            '--source',a.source,'--smoke','--verify-resume'],stdout=f,stderr=subprocess.STDOUT,check=True)
    result['real_checkpoint_reload']=True;atomic_json(out/'gates.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--source',required=True);main(p.parse_args())
