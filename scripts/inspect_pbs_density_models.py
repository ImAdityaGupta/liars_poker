"""Small saved-model inspection, including whether conditional experts collapse."""
import time
import torch
from scripts.run_pbs_context_research import OUT,setup,read,atomic
from scripts.control_pbs_leaf_study import same
from scripts.probe_pbs_data_density import RangeData,FOLDER
from scripts.pbs_context_m import ContextM
from scripts.pbs_bayesian_leaf import BayesianLeaf


@torch.no_grad()
def run():
    while same(read(OUT/'density_launch.json')):time.sleep(5)
    assert read(OUT/'queue.json').get('stage')=='complete'
    d,t,c,original=setup();base=(original.call_utility+original.correction).clamp(-1,1)
    rows=[]
    for path in sorted(FOLDER.glob('rows_*.pt'),key=lambda p:int(p.stem.split('_')[1])):
        rows+=torch.load(path,map_location='cpu',weights_only=False)
    ds=RangeData(d,rows);results={}
    for name in ('conditional_128','conditional_512','game_512'):
        saved=torch.load(FOLDER/f'{name}.pt',map_location=d.device,weights_only=False);claim=saved['claim']
        net=BayesianLeaf(d,t,base,updates=128) if saved['kind']=='game' else ContextM(d,t,base,'global4').to(d.device)
        for key,value in saved['state'].items():
            target=net.state_dict()[key]
            if key in ('experts','claim.weight','hand_weights','hand_bias'):target[claim:claim+1].copy_(value)
            else:target.copy_(value)
        metrics=ds.metrics(net,ds.valid)
        result=dict(step=saved['step'],validation=metrics)
        if saved['kind']=='game':
            result['expert_difference_rms']=float((net.experts[claim,0]-net.experts[claim,1]).square().mean().sqrt())
            net.clear()
        else:
            gate=net.gate(ds.last,ds.x,ds.y)[:,0]
            result.update(mean_gate=gate.mean(0).cpu().tolist(),gate_std=gate.std(0).cpu().tolist(),
                mean_entropy=float((-(gate*gate.clamp_min(1e-30).log()).sum(1)).mean()),
                expert_spread_rms=float(net.experts[claim].var(0,unbiased=False).mean().sqrt()))
        results[name]=result;del net
    atomic(OUT/'density_model_inspection.json',results)
    print(results)


if __name__=='__main__':run()
