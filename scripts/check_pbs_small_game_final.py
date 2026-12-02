"""Final equal-data/parameter comparisons on the saved fresh real PBSs."""
import time
import numpy as np
import torch
from scripts.run_pbs_context_research import OUT,setup,read,atomic,event
from scripts.control_pbs_leaf_study import same
from scripts.probe_pbs_data_density import FOLDER,RangeData
from scripts.check_pbs_density_transfer import load_model


@torch.no_grad()
def run():
    while same(read(OUT/'small_game_actor_only_launch.json')):time.sleep(5)
    assert read(OUT/'queue.json').get('stage')=='complete'
    d,t,c,original=setup();base=(original.call_utility+original.correction).clamp(-1,1)
    rows=torch.load(FOLDER/'transfer_rows.pt',map_location='cpu',weights_only=False);ds=RangeData(d,rows,split_at=0)
    result=dict(models={},pairs={},interpretation='32 reused fresh real PBSs; selected checkpoints use the separate 128-position interpolation set. Predictions only, not policy scores.')
    for name in ('dense_512','extended/actor2_opponent2','extended/actor4_opponent4','extended/actor4_opponent1'):
        net=load_model(name,d,t,base,original);metrics=ds.metrics(net,ds.valid)
        pred=net.predict(ds.last,ds.x,ds.y,ds.actor)
        mse=((pred-ds.target).square()*ds.posterior).sum(1).cpu().numpy()
        result['models'][name]=dict(metrics=metrics,mse=mse.tolist())
        if hasattr(net,'clear'):net.clear()
        del net
    ids=np.random.default_rng(26112698).integers(len(rows),size=(20000,len(rows)))
    for name,ref in [('extended/actor2_opponent2','dense_512'),('extended/actor4_opponent4','dense_512'),
                     ('extended/actor2_opponent2','extended/actor4_opponent1'),('extended/actor4_opponent4','extended/actor2_opponent2')]:
        a=np.asarray(result['models'][name]['mse']);b=np.asarray(result['models'][ref]['mse'])
        diff=np.sqrt(a[ids].mean(1))-np.sqrt(b[ids].mean(1))
        result['pairs'][name+'_vs_'+ref]=dict(difference=float(np.sqrt(a.mean())-np.sqrt(b.mean())),ci95=np.quantile(diff,[.025,.975]).tolist())
    atomic(OUT/'small_game_final_check.json',result);event(stage='small_game_final_check_complete')
    print(result)


if __name__=='__main__':run()
