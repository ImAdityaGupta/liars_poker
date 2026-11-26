"""Matched full solver parity and timing of a computation-only optimization."""
import gc,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_sog_explicit_choice import ExplicitChoiceEngine,ExplicitChoiceSearch
from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')


@torch.no_grad()
def main():
    d,t,c=setup();net=ChoiceMatrixValue(d,t)
    state=torch.load(OUT/'matrix_choice_4000_211101.pt',map_location='cpu',weights_only=False)
    net.correction.copy_(state['model']['correction']);net.prepare();torch.manual_seed(2111219)
    for last in (-1,14,40):
        history=0 if last<0 else 1|(1<<last)
        one=d.new_full((1,len(d)),1/len(d));q=ExplicitChoiceSearch(d,t,net,updates=16).solve(history,one,one)
        tree=q.e.tree;del q;gc.collect();torch.cuda.empty_cache()
        for batch in (1,8,32):
            x=torch.rand(batch,len(d),device=d.device);x/=x.sum(1,keepdim=True)
            y=torch.rand_like(x);y/=y.sum(1,keepdim=True);reference=None
            for cls in (ExplicitChoiceEngine,FastExplicitChoiceEngine):
                e=cls(tree,d,t,batch,net=net,graph=True);e.compile(x,y);e.advance(8)
                torch.cuda.synchronize();start=time.perf_counter();e.advance(128);torch.cuda.synchronize()
                seconds=time.perf_counter()-start
                result=[z.cpu() for z in (*e.p,*e.reg,e.choice_reg,*e.inspect()[2],*e.inspect()[3])]
                if reference is None:reference=result
                else:
                    for u,v in zip(result,reference):torch.testing.assert_close(u,v,rtol=0,atol=0)
                row=dict(stage='timing',last=last,batch=batch,engine=cls.__name__,edges=tree.e,updates=128,
                    seconds=seconds,bit_exact=cls is FastExplicitChoiceEngine,
                    utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
                print(json.dumps(row),flush=True)
                with (OUT/'fast_choice_events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                e.close();del e,result;gc.collect();torch.cuda.empty_cache()
            del reference,x,y;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()
