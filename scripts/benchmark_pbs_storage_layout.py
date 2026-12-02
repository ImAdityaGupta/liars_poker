"""Compression of actual early suffix regrets under alternative layouts."""
import argparse
import gc
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.benchmark_pbs_nvcomp import check
from scripts.pbs_row_codec import RowHalf
from scripts.pbs_regret_codec import make_codec
from scripts.pbs_partition_reference import HalfPassEngine
from scripts.pbs_combinatorial_tree import CombinatorialTree
from scripts.run_pbs_continuation_policy import load


@torch.no_grad()
def main(a):
    d,t,c,net,_=load('game',512)
    tree=CombinatorialTree(69,a.last,0,'cuda',4)
    e=HalfPassEngine(tree,d,t,net=net,graph=True);e.discard_average_storage()
    x=d.new_full((1,len(d)),1/len(d));e.compile(x,x)
    records=[]
    for stop in a.updates:
        e.advance(stop-int(e.counter));torch.cuda.synchronize()
        for name,z in [('reg0',e.reg[0]),('reg1',e.reg[1]),('choice',e.choice_reg),('response',e.response_reg)]:
            for precision in ('stochastic','fixed12','fixed10','rowhalf'):
                codec=RowHalf(z,salt=291129) if precision=='rowhalf' else make_codec(z,precision,291129)
                q,scale=codec.encode(z,e.counter)
                for algorithm in ('ANS','LZ4','Cascaded'):
                    row=check(q,algorithm,repeats=2)
                    row.update(name=name,precision=precision,update=stop,scale_bytes=scale.numel()*4,
                               original_f32_bytes=z.numel()*4)
                    records.append(row);event(stage='storage_layout',**row)
                del codec,q,scale;gc.collect();torch.cuda.empty_cache()
        atomic(OUT/f'storage_layout_l{a.last}.json',dict(rows=records))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--last',type=int,default=1)
    p.add_argument('--updates',type=int,nargs='+',default=[1,16,128]);main(p.parse_args())
