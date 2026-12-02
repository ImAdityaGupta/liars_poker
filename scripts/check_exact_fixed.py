"""CPU exhaustive checks of fixed-policy prefix integration and retained tails."""
import json
import torch
from scripts.pbs_exact_fixed import FixedRows,FixedOpening


class Block:
    def __init__(self,rows):self.table=rows
    def covers(self,history):return history in self.table
    def rows(self,history):return self.table[history]

class BatchedBlock(Block):
    def rows_many(self,histories):return torch.stack([self.table[h] for h in histories])


def main():
    torch.set_num_threads(2);worst=0.;tests=0
    for seed in range(8):
        torch.manual_seed(seed);h,k=3,6
        d=torch.rand(h,h,dtype=torch.float64);d=(d+d.T);d/=d.sum()
        truth=torch.randint(2,(h,h,k)).double();truth=torch.triu(truth.permute(2,0,1))
        truth=(truth+truth.transpose(1,2)-torch.diag_embed(truth.diagonal(dim1=1,dim2=2))).permute(1,2,0)
        blocks=[]
        for seat in (0,1):
            table={}
            for history in range(1<<k):
                last=history.bit_length()-1;p=torch.zeros(h,k+1,dtype=torch.float64)
                legal=([0] if last>=0 else [])+list(range(last+2,k+1))
                p[:,legal]=torch.rand(h,len(legal),dtype=torch.float64);p/=p.sum(1,keepdim=True)
                table[history]=p
            blocks.append((Block if seed%2==0 else BatchedBlock)(table))
        mixed=[0,1,3,7,15]
        got=FixedRows(blocks,'cpu').rows(mixed)
        expected=torch.stack([blocks[h.bit_count()%2].rows(h) for h in mixed])
        torch.testing.assert_close(got,expected,rtol=0,atol=0)
        def brute(history,joint,seat):
            actor=history.bit_count()%2;last=history.bit_length()-1;p=blocks[actor].rows(history);answer=0.
            for action in range(k+1):
                if not bool(p[:,action].any()):continue
                w=joint*(p[:,action,None] if actor==0 else p[None,:,action])
                if action==0:
                    win=truth[:,:,last] if actor==1 else 1-truth[:,:,last]
                    answer+=float((w*(win if seat==0 else 1-win)).sum())
                else:answer+=brute(history|(1<<(action-1)),w,seat)
            return answer
        for seat in (0,1):
            target=brute(0,d,seat)
            for limit,min_mass in ((None,0.),(2,0.),(4,.005)):
                e=FixedOpening(FixedRows(blocks,'cpu'),d,truth,seat,batch=7)
                r=e.integrate(max_ply=limit,min_mass=min_mass)
                value=r['win_contribution']
                for f in e.frontier:
                    joint=d*f.x[:,None]*f.y[None,:];joint/=joint.sum()
                    value+=f.mass*brute(f.history,joint,seat)
                error=abs(value-target);worst=max(worst,error);assert error<1e-12,(seed,seat,limit,error)
                tests+=1
    print(json.dumps(dict(passed=True,cases=tests,max_error=worst,check='full prefix and exact completion of every retained tail')))

if __name__=='__main__':main()
