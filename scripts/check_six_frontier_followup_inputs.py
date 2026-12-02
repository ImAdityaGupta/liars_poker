"""CPU preflight for the queued independent prediction test."""
import json,hashlib,argparse,time
import torch
from scripts.pbs_six_frontier_study import OUT,atomic
from scripts.prepare_six_frontier_holdout import key

def main(include_originals=False):
    training=torch.load(OUT/'inputs_expanded.pt',map_location='cpu',weights_only=False)
    test=torch.load(OUT/'holdout/inputs.pt',map_location='cpu',weights_only=False)
    selection=json.loads((OUT/'holdout/selection.json').read_text())
    used={r[k] for r in training for k in ('source_history','donor_history')}
    old={key(r) for r in training};seen=set()
    for r in test:
        assert r['source_history'] not in used and key(r) not in old
        assert r['key']==key(r) and r['key'] not in seen;seen.add(r['key'])
        assert r['family']=='test' and r['actor']==0
        assert (OUT/f'teachers/e65536/tree_{r["last"]:02d}.json').is_file()
        assert all(torch.isfinite(r[k]).all() and (r[k]>=0).all() and abs(float(r[k].sum())-1)<1e-5 for k in ('x','y'))
    assert len(test)==selection['unique'] and set(selection['keys'])==seen
    bank=json.loads((OUT/'matrix_selection.json').read_text())['selected']
    assert bank['sha256']==selection['selected_model_sha256']
    with open(bank['model'],'rb') as f:assert hashlib.sha256(f.read()).hexdigest()==bank['sha256']
    if include_originals:
        secondary=OUT/'holdout/secondary_comparison.json'
        model=OUT/'fits/e65536_u512_warm_originals/model.pt'
        with model.open('rb') as f:sha=hashlib.sha256(f.read()).hexdigest()
        if secondary.exists():assert json.loads(secondary.read_text())['sha256']==sha
        else:
            assert not list((OUT/'labels/e65536_u512_holdout/rows').glob('*.pt')),'Cannot amend secondary test after labels have been seen'
            atomic(secondary,dict(model=str(model),sha256=sha,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                reason='Secondary test of augmentation benefit, declared before independent labels. Does not alter selected bank or policy branch.'))
    result=dict(passed=True,unique=len(test),draws=selection['draws'],cached_teachers_available=True,
        selected_bank_unchanged=True,no_source_or_donor_history_overlap=True)
    atomic(OUT/'holdout/preflight.json',result);print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--include-originals',action='store_true');main(p.parse_args().include_originals)
