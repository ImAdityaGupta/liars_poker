"""Audit cheap interior targets, including independently solved same subtrees."""
import argparse,gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from collections import defaultdict
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,diverse_rows
from scripts.pbs_sog_explicit_choice import ExplicitChoiceSearch,ExplicitChoiceEngine
from scripts.pbs_sog_internal_labels import interior_candidates,inherited_tree
from scripts.run_pbs_sog import atomic,save,history_for
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')


def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    atomic(OUT/'interior_target_status.json',v)
    with (OUT/'interior_target_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


@torch.no_grad()
def main(a):
    d,t,c=setup();state=torch.load(OUT/'matrix_choice_4000_211101.pt',map_location='cpu',weights_only=False)
    net=model(d,t,c,'matrix_choice',state=state['model']);net.requires_grad_(False)
    pool=torch.load(OUT/'matrix_cycles/queries_00.pt',map_location='cpu',weights_only=False)
    rows=diverse_rows([r for r in pool if r.get('label_origin')=='new_query'],a.parents,seed=415)
    groups=defaultdict(list)
    for r in rows:groups[r['last'],r['actor']].append(r)
    all_rows=[];checked=0;parent_time=mining_time=0.;eligible=accepted=0
    for (last,actor),group in sorted(groups.items()):
        x=torch.stack([r['x'] for r in group]).to(d);y=torch.stack([r['y'] for r in group]).to(d)
        start=time.perf_counter();q=ExplicitChoiceSearch(d,t,net,updates=a.updates).solve(history_for(last,actor),x,y)
        parent_time+=time.perf_counter()-start;start=time.perf_counter()
        found,counts=interior_candidates(q,[r['history'] for r in group],gap_limit=a.gap)
        mining_time+=time.perf_counter()-start;eligible+=counts['eligible'];accepted+=counts['accepted'];all_rows.extend(found)
        log(stage='parent',last=last,batch=len(group),**counts,parent_seconds=parent_time,mining_seconds=mining_time)
        # Spread checks across parent groups instead of using only the first.
        for row in found[:max(1,a.checks//max(1,len(groups)))]:
            if checked>=a.checks:break
            tr=inherited_tree(q.e.tree,row['node']);xx=row['x'][None].to(d);yy=row['y'][None].to(d)
            e=ExplicitChoiceEngine(tr,d,t,net=net,graph=True);e.compile(xx,yy);e.advance(a.check_updates)
            _,_,v,br=e.inspect();m0,m1=yy@d.T,xx@d;joint=(xx*m0).sum()
            target=[v[s][:,0]/(m0,m1)[s].clamp_min(1e-30) for s in (0,1)]
            oldvalues=[row['v0'][None].to(d),row['v1'][None].to(d)]
            weights=(xx*m0/joint,yy*m1/joint)
            rmse=torch.stack([((target[s]-oldvalues[s]).square()*weights[s]).sum() for s in (0,1)]).mean().sqrt()
            old_ev=(oldvalues[0]*weights[0]).sum();new_ev=(target[0]*weights[0]).sum()
            old_n=row['node'];b=row['batch_index'];rx=q.reach[0][b,old_n];ry=q.reach[1][b,old_n]
            old_joint=(rx*(ry@d.T)).sum()
            old_bounds=[-(q.br[1][b,old_n]*ry).sum()/old_joint,(q.br[0][b,old_n]*rx).sum()/old_joint]
            bounds=[-(br[1][:,0]*yy).sum()/joint,(br[0][:,0]*xx).sum()/joint]
            assert old_bounds[0]<=bounds[1]+2e-5 and bounds[0]<=old_bounds[1]+2e-5,'Same-game equilibrium intervals disagree'
            log(stage='check',history=str(row['history']),last=row['last'],edges=tr.e,
                inherited_gap=row['local_gap'],new_gap=float(bounds[1]-bounds[0]),
                head_rmse=float(rmse),public_value_difference=float(new_ev-old_ev),
                inherited_bounds=[float(v) for v in old_bounds],new_bounds=[float(v) for v in bounds])
            checked+=1;e.close();del e,tr;gc.collect();torch.cuda.empty_cache()
        del q,x,y;gc.collect();torch.cuda.empty_cache()
    save(OUT/'interior_target_rows.pt',all_rows)
    log(stage='complete',parents=len(rows),eligible=eligible,accepted=accepted,checked=checked,
        parent_seconds=parent_time,mining_seconds=mining_time,
        labels_per_original_parent=1+accepted/max(1,len(rows)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parents',type=int,default=16);p.add_argument('--checks',type=int,default=16)
    p.add_argument('--updates',type=int,default=512);p.add_argument('--check-updates',type=int,default=2048);p.add_argument('--gap',type=float,default=.01)
    try:main(p.parse_args())
    except Exception:log(stage='failed',error=traceback.format_exc());raise
