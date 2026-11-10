"""Fit alternate value representations on the unchanged saved teacher dataset."""
import argparse,json,os,sys,time,math
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
from scripts.pbs18_core import game18,Tree
from scripts.pbs18_value_v2 import FeatureValueNet
from scripts.run_pbs18_iterative import metrics,save


def remove_training_overlap(train,validation):
    def keys(z):
        swap=z['actor'][:,None]==1
        xy=torch.cat((torch.where(swap,z['y'],z['x']),torch.where(swap,z['x'],z['y'])),1)
        return [(int(l),r.tobytes()) for l,r in zip(z['last'],np.round(xy.numpy(),6))]
    seen=set(keys(train));keep=torch.tensor([i for i,k in enumerate(keys(validation)) if k not in seen],dtype=torch.long)
    return {k:v[keep] for k,v in validation.items()},len(validation['x'])-len(keep)


def main(a):
    torch.set_num_threads(1);torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    train=torch.load(a.data,weights_only=True);validation=torch.load(a.validation,weights_only=True)
    validation,overlap=remove_training_overlap(train,validation)
    print(json.dumps(dict(kind='validation_overlap_check',removed=overlap,remaining=len(validation['x']))),flush=True)
    d,t,c=game18('cuda');net=FeatureValueNet(d,t,c,width=a.width,rich=not a.plain).cuda()
    if a.initialize:
        state=torch.load(a.initialize,map_location='cuda',weights_only=True)
        net.load_state_dict(state['model'])
    data={k:v.cuda() for k,v in train.items()}
    with torch.no_grad():
        features=tuple(z.detach() for z in net.features(data['last'],data['x'],data['y'],data['actor']))
        marg=net.marginals(data['x'],data['y'])
        weights=[torch.full_like(z,1/10) if a.uniform_loss else .9*z+.1/10 for z in marg]
    opt=torch.optim.Adam(net.parameters(),lr=a.lr)
    best=float('inf');started=time.perf_counter()
    policy_tree=Tree(d,t,-1,0) if a.select_depth else None
    def log(row):
        print(json.dumps(row),flush=True)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    if policy_tree is not None and a.initialize:
        from scripts.pbs18_search_audit import block_policy
        net.eval();xx=d.new_full((1,10),.1)
        pi=block_policy(policy_tree,net,xx,xx,updates=256,depth=a.select_depth,exact_tail=6,mode='average')
        best=float(policy_tree.evaluate(pi,xx,xx)['gap_percent'][0]);del pi
        row=dict(update=0,kind='incumbent',exact_gap_percent=best,source=a.initialize)
        log(row)
        save(out/'model.pt',dict(model={k:v.cpu() for k,v in net.state_dict().items()},
            architecture='features_v2',width=a.width,rich=not a.plain,update=0,metrics=row))
        (out/'model.json').write_text(json.dumps(row,indent=2));net.train()
    for step in range(a.steps):
        ix=torch.randint(len(data['x']),(a.batch,),device='cuda')
        if a.fresh_start>=0:
            ix[:a.batch//2]=torch.randint(a.fresh_start,len(data['x']),(a.batch//2,),device='cuda')
        for group in opt.param_groups:group['lr']=a.lr*(.1+.9*(1+math.cos(math.pi*step/a.steps))/2)
        v=net.from_features(*(z[ix] for z in features))
        loss=sum(((v[s]-data['v'+str(s)][ix]).square()*weights[s][ix]).sum(1).mean() for s in (0,1))/2
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
        if (step+1)%a.check==0 or step+1==a.steps:
            net.eval();score=metrics(net,validation);tr=metrics(net,train)
            row=dict(update=step+1,seconds=time.perf_counter()-started,validation=score,training=tr,loss=float(loss.detach()),validation_overlap_removed=overlap)
            selection=score['weighted_rmse']
            if policy_tree is not None:
                from scripts.pbs18_search_audit import block_policy
                xx=d.new_full((1,10),.1)
                pi=block_policy(policy_tree,net,xx,xx,updates=256,depth=a.select_depth,exact_tail=6,mode='average')
                ev=policy_tree.evaluate(pi,xx,xx)
                row['exact_gap_percent']=float(ev['gap_percent'][0])
                selection=row['exact_gap_percent'];del pi,ev
            log(row)
            if selection<best:
                best=selection;save(out/'model.pt',dict(model={k:v.cpu() for k,v in net.state_dict().items()},
                    architecture='features_v2',width=a.width,rich=not a.plain,update=step+1,metrics=row))
                (out/'model.json').write_text(json.dumps(row,indent=2))
            net.train()
    log(dict(kind='complete',best=best))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True)
    ap.add_argument('--data',default='artifacts/pbs18_20261103/iterative/training03.pt')
    ap.add_argument('--validation',default='artifacts/pbs18_20261103/iterative/validation.pt')
    ap.add_argument('--plain',action='store_true');ap.add_argument('--width',type=int,default=512)
    ap.add_argument('--steps',type=int,default=20000);ap.add_argument('--batch',type=int,default=2048)
    ap.add_argument('--lr',type=float,default=.0005);ap.add_argument('--check',type=int,default=2000)
    ap.add_argument('--seed',type=int,default=617)
    ap.add_argument('--initialize',default='');ap.add_argument('--fresh-start',type=int,default=-1)
    ap.add_argument('--uniform-loss',action='store_true')
    ap.add_argument('--select-depth',type=int,default=0)
    main(ap.parse_args())
