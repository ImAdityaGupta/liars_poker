"""Matched teacher targets: FP32 reference, TF32, and three-term tensor kernels."""
import gc,time,json
import torch
from scripts.label_six_frontier import setup,inputs,tree_for,inspect
from scripts.six_frontier_teacher_engine import TensorTeacher
from scripts.pbs_continuation_game_engine import ContinuationGameEngine
from scripts.pbs_six_frontier_study import OUT,atomic,event,save

@torch.no_grad()
def main():
    rows=inputs(OUT/'inputs_expanded.pt');d,t,c,net=setup();reports=[]
    for last in (16,28,44):
        rr=[r for r in rows if r['last']==last and r['kind']=='original'][:8]
        tree=tree_for(last,rows,d,t,net,65536)
        x=torch.stack([r['x'] for r in rr]).to(d);y=torch.stack([r['y'] for r in rr]).to(d)
        posterior=torch.cat((x*(y@d.T),y*(x@d)),1);posterior/=posterior.sum(1,keepdim=True)
        reference=None
        for kind in ('fp32','tf32','tensor_leaf','tensor_all'):
            torch.set_float32_matmul_precision('high' if kind=='tf32' else 'highest')
            cls=TensorTeacher if kind.startswith('tensor') else ContinuationGameEngine
            torch.cuda.reset_peak_memory_stats();e=cls(tree,d,t,len(rr),net=net,graph=True)
            if kind=='tensor_all':e.tensor_matmul=True
            tick=time.perf_counter();e.compile(x,y);torch.cuda.synchronize();compiled=time.perf_counter()-tick
            tick=time.perf_counter();e.advance(512);torch.cuda.synchronize();seconds=time.perf_counter()-tick
            # All targets and gaps receive the same high-precision inspection.
            torch.set_float32_matmul_precision('highest');e.tensor_matmul=False
            values,gap=inspect(e,x,y);z=torch.cat(values,1)
            if reference is None:reference=z.clone()
            delta=z-reference;rmse=(delta.square()*posterior).sum(1).mean().sqrt()
            row=dict(kind=kind,last=last,batch=len(rr),seconds=seconds,seconds_per_label=seconds/len(rr),compile_seconds=compiled,
                weighted_rmse=float(rmse),max_abs=float(delta.abs().max()),gap_mean=float(gap.mean()),gap_max=float(gap.max()),
                peak_gib=torch.cuda.max_memory_allocated()/2**30)
            reports.append(row);atomic(OUT/'tensor_teacher_benchmark.json',reports);event(stage='tensor_teacher_check',**row)
            save(OUT/f'tensor_calibration/c{last}_{kind}.pt',dict(rows=rr,values=z.cpu(),gap=gap.cpu(),report=row))
            e.close();del e,z,values,gap;gc.collect();torch.cuda.empty_cache()
        del tree,reference;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
