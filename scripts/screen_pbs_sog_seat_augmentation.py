"""Cold-fit exact player-renaming augmentation; paired holdout groups stay together.

Symmetry applies to the symmetric 5v5 continuation game, not asymmetric specs.
Finite teacher labels remain approximate; augmentation does not make them exact.
"""
import gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,CallLeaf,FitData,fit,save_model
from scripts.pbs_sog_call_search import DirectCallSearch
from scripts.run_pbs_sog import history_for,atomic
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')

def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic(OUT/'augmentation_status.json',v)
    with (OUT/'augmentation_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)

def swapped(row):
    return dict(row,x=row['y'],y=row['x'],v0=row['v1'],v1=row['v0'],actor=1-row['actor'],key=row['key']+'_seat_swap',source='seat_augmentation')

def main():
    d,t,c=setup();torch.testing.assert_close(d,d.T,rtol=0,atol=0);torch.testing.assert_close(t,t.transpose(0,1),rtol=0,atol=0)
    base=torch.load(OUT/'labels.pt',map_location='cpu',weights_only=False)
    extra=torch.load(OUT/'expanded_labels.pt',map_location='cpu',weights_only=False)
    net=model(d,t,c,'small');pairs=[r for r in base if r['last']==60][:4]
    assert pairs
    x=torch.stack([r['x'] for r in pairs]).to(d);y=torch.stack([r['y'] for r in pairs]).to(d)
    with torch.no_grad():
        # Terminal teacher: no learned values or growth-policy asymmetry.
        answers=[]
        for actor,xx,yy in [(0,x,y),(1,y,x)]:
            q=DirectCallSearch(d,t,CallLeaf(net),updates=2048).solve(history_for(60,actor),xx,yy)
            answers.append(q.labels());gap=q.metrics['entered_leaf_game_gap_mean'];del q;gc.collect();torch.cuda.empty_cache()
        weights=torch.cat(net.marginals(x,y),1)/2
        err=float(((torch.cat(answers[0],1)-torch.cat(answers[1][::-1],1)).square()*weights).sum(1).mean().sqrt())
        assert err<.01,(err,gap)
        log(stage='symmetry_gate',target_rms=err,terminal_gap=gap)
    del answers,x,y,net;gc.collect();torch.cuda.empty_cache()
    for name,rows in [('base',base),('expanded',base+extra)]:
        for seed in (211101,211102):
            net=model(d,t,c,'small',seed);data=FitData(net,rows+[swapped(r) for r in rows])
            original=data.valid[data.valid<len(base)]
            mirror=data.valid[(data.valid>=len(rows))&(data.valid<len(rows)+len(base))]
            assert len(original)==len(mirror)==207
            def event(**v):log(dataset=name,seed=seed,original_valid=data.metrics(net,original),mirrored_valid=data.metrics(net,mirror),**v)
            fit(net,data,8000,log=event)
            save_model(OUT/f'small_{name}_augmented_{seed}.pt',net,'small',rows=len(data.rows),valid=data.metrics(net,original))
            del net,data;gc.collect();torch.cuda.empty_cache()
    log(stage='complete')

if __name__=='__main__':
    try:main()
    except Exception:log(stage='failed',error=traceback.format_exc());raise
