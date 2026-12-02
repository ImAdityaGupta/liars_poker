"""Small stratified test of teacher-budget sensitivity; no fitting or selection.

Uses untouched holdout histories and training-only tree selection. This is a
diagnostic, not a representative estimate of whole-policy strength.
"""
import gc,json,time
import numpy as np
import torch
from scripts.pbs_six_frontier_study import OUT,atomic,save,event
from scripts.label_six_frontier import setup,inputs,tree_for,inspect
from scripts.pbs_continuation_game_engine import ContinuationGameEngine
from scripts.pbs_grouped_continuation_fit import GroupedFit
from scripts.fit_pbs_continuation_games import data_tensors,stack_data

class RootOnlySolution:
    """Tree selection needs the topology and root BR, not four full value arrays."""
    def __init__(self,e,history,protected):
        self.e=e;self.history=history;self.protected=protected
        p=e.average();roots=e.entered(average=True);updating=e.updating
        try:
            e.updating=True;reach=e.reaches(p,*roots)
        finally:e.updating=updating
        initial=e._workspace()[2];self.br=[]
        for seat in (0,1):
            if len(e.tree.boundary):e.leaves(reach,seat,initial_values=initial,best_response=True)
            value,_=e.backup(p,reach,seat,None,best_response=True,initial_values=initial,return_q=False)
            self.br.append(value[:,:1].clone())

def check_compact(d,t,net):
    from scripts.pbs_large_tree import LargeTree
    from scripts.pbs_sog import Solution
    tree=LargeTree(69,52,0,d.device,2,[]);x=d.new_full((2,len(d)),1/len(d));y=x.clone()
    e=ContinuationGameEngine(tree,d,t,2,net=net,graph=True);e.compile(x,y);e.advance(16);e.close()
    full=Solution(e,1<<52,None);reference=[z[:,:1].clone() for z in full.br]
    del full;gc.collect();compact=RootOnlySolution(e,1<<52,None)
    error=max(float((a-b).abs().max()) for a,b in zip(reference,compact.br))
    assert error<1e-5,error
    atomic(OUT/'stronger_teacher/compact_inspection_check.json',dict(max_root_br_difference=error,
        note='Same engine state; full original inspection compared with root-only reusable workspace.'))
    e.close();del compact,e,tree;gc.collect();torch.cuda.empty_cache()

@torch.no_grad()
def main():
    folder=OUT/'stronger_teacher';folder.mkdir(exist_ok=True)
    oldrows=[torch.load(p,map_location='cpu',weights_only=False)
        for p in sorted((OUT/'labels/e65536_u512_holdout/rows').glob('*.pt'))]
    claims=sorted({r['last'] for r in oldrows});chosen=[]
    for wish in (8,14,20,28,40,52):
        avail=[c for c in claims if c not in chosen]
        if avail:chosen.append(min(avail,key=lambda c:abs(c-wish)))
    rng=np.random.default_rng(202612011145);groups={}
    for c in chosen:
        bank=[r for r in oldrows if r['last']==c];rng.shuffle(bank);groups[c]=bank[:4]
    selection=dict(claims=chosen,keys={str(c):[r['key'] for r in rr] for c,rr in groups.items()},
        note='Stratified budget sensitivity only; selected before any stronger labels.')
    path=folder/'selection.json'
    if path.exists():assert json.loads(path.read_text())==selection
    else:atomic(path,selection)
    d,t,counts,net=setup();training=inputs(OUT/'inputs_expanded.pt');check_compact(d,t,net)
    model=json.loads((OUT/'matrix_selection.json').read_text())['selected']['model']
    fitted=torch.load(model,map_location=d.device,weights_only=False)['experts'];report=[]
    for last,rr in groups.items():
        out=folder/f'c{last:02d}.json'
        if out.exists():report.append(json.loads(out.read_text()));continue
        x=torch.stack([r['x'] for r in rr]).to(d);y=torch.stack([r['y'] for r in rr]).to(d)
        post=torch.cat((x*(y@d.T),y*(x@d)),1);post/=post.sum(1,keepdim=True)
        prior=torch.cat((torch.stack([r['v0'] for r in rr]),torch.stack([r['v1'] for r in rr])),1).to(d)
        data=stack_data([data_tensors(d,rr)]);predictor=GroupedFit(d,t,net.experts.mean((1,2)),[last],'game')
        pred={}
        for name,bank in (('original',net.experts),('refitted',fitted)):
            predictor.experts.copy_(bank[[last]]);pred[name]=predictor.predict(data['x'],data['y'],updates=256)[0].clone()
        del predictor,data
        from scripts import pbs_large_search as search_module
        previous_solution=search_module.Solution
        try:
            search_module.Solution=RootOnlySolution
            tree=tree_for(last,training,d,t,net,262144)
        finally:search_module.Solution=previous_solution
        e=ContinuationGameEngine(tree,d,t,len(rr),net=net,graph=True);e.compile(x,y)
        began=time.perf_counter();steps=[];vectors={};previous=0
        for updates in (512,1024):
            for it in range(previous,updates,128):
                e.advance(min(128,updates-it));event(stage='teacher_budget_check',last=last,batch=len(rr),
                    edges=tree.e,update=it+min(128,updates-it),updates=1024)
            values,gap=inspect(e,x,y);value=torch.cat(values,1);vectors[updates]=value.cpu()
            rmse=lambda z:float(((z-value).square()*post).sum(1).mean().sqrt())
            row=dict(updates=updates,rmse_from_saved_64k=rmse(prior),gap_mean=float(gap.mean()),gap_max=float(gap.max()),
                original_rmse=rmse(pred['original']),refitted_rmse=rmse(pred['refitted']),seconds=time.perf_counter()-began)
            if previous:row['iteration_drift']=rmse(vectors[previous].to(d))
            steps.append(row);previous=updates
        result=dict(last=last,rows=len(rr),edges=tree.e,steps=steps,
            saved_teacher_original_rmse=float(((pred['original']-prior).square()*post).sum(1).mean().sqrt()),
            saved_teacher_refitted_rmse=float(((pred['refitted']-prior).square()*post).sum(1).mean().sqrt()))
        save(folder/f'c{last:02d}.pt',dict(rows=rr,values=vectors,posterior=post.cpu()))
        atomic(out,result);report.append(result);atomic(folder/'report.json',report)
        e.close();del e,tree,x,y,post,prior,pred,value,values,gap;gc.collect();torch.cuda.empty_cache()
    atomic(folder/'complete.json',dict(claims=len(report),rows=sum(r['rows'] for r in report),
        note='No model changes. Original frozen M at teacher leaves; cannot test its bootstrap bias.'))

if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        failure=dict(stage='failed',task='stronger_teacher_check',traceback=traceback.format_exc())
        atomic(OUT/'teacher_check_failed.json',failure);atomic(OUT/'queue.json',failure);raise
