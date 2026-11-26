"""Locate batch-shape numerical differences before accepting packed kernels."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from tests.test_pbs_matrix_blocks import fixture
from scripts.pbs_matrix_blocks import MatrixBlockTree,MatrixBlockEngine

with torch.no_grad():
    torch.set_num_threads(1)
    d,t,x,y,net=fixture('cuda');tr=MatrixBlockTree(5,-1,1,'cuda',3)
    xx=torch.cat((x,x.flip(-1)));yy=torch.cat((y,y.flip(-1)))
    engines=[MatrixBlockEngine(tr,d,t,2,net=net,graph=False,leaf_chunk=1),
             MatrixBlockEngine(tr,d,t,1,net=net,graph=False,leaf_chunk=4096)]
    engines[0].configure(xx,yy);engines[1].configure(xx[1:],yy[1:])
    for it in range(1,65):
        for e in engines:e.step()
        for seat in (0,1):
            a,b=engines[0].p[seat][1],engines[1].p[seat][0];err=(a-b).abs()
            if float(err.max())>.01:
                loc=(err>.01).nonzero().cpu().tolist();out=[]
                for edge,hand in loc:
                    node=int(tr.parents[seat][edge]);start=int(tr.offsets[node]);degree=int(tr.degrees[node])
                    es=tr.local[start:start+degree]
                    row=dict(it=it,seat=seat,local_edge=edge,hand=hand,node=node,mask=tr.masks[node],variants=[])
                    for n,e in enumerate(engines):
                        ii=1 if n==0 else 0
                        reach=e.reaches(e.p,e.x,e.y);leaf=e.leaves(reach,seat)
                        v,q=e.backup(e.p,reach,seat,leaf)
                        mass=reach[1-seat][ii,node]@(d.T if seat==0 else d)
                        row['variants'].append(dict(p=e.p[seat][ii,es,hand].cpu().tolist(),
                            regrets=e.reg[seat][ii,es,hand].cpu().tolist(),q=q[ii,es,hand].cpu().tolist(),
                            opponent_mass=float(mass[hand]),own_mass=float(reach[seat][ii,node,hand])))
                    out.append(row)
                print(json.dumps(out,indent=2));sys.exit(0)
    print('No material divergence')
