"""Prepare independent construction beliefs for public query histories only."""
import argparse,os,sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs_sparse_opening_rows import selected_rows,states_from_rows
from scripts.run_pbs_surrogate_audit import SOURCE,OUT,open_db
from scripts.run_pbs30 import atomic_json


def main(start=16):
    torch.set_num_threads(2);tag='A011';folder=SOURCE/'preserved_openings'/tag
    meta=torch.load(folder/'metadata.pt',map_location='cpu',weights_only=False);assert not meta['raw_beliefs']
    topo=meta['topology'];histories=set()
    # Only the public history is retained from each untouched prefix file.
    for i in range(start,64):
        s=torch.load(SOURCE/tag/'states'/f'p1_{i:04d}.pt',map_location='cpu',weights_only=False)
        if len(s['actions'])==3 and not s['done']:histories.add(int(s['history']))
        del s
    db=open_db(tag,0);histories.update(int(h,16) for h, in db.execute("SELECT hid FROM block_arrays WHERE kind='decision'") if int(h,16).bit_count()==3);db.close()
    roots=sorted({h|(1<<c) for h in histories for c in range(h.bit_length(),68) if topo.route(0,h|(1<<c))[2]==h|(1<<c)})
    edges=sorted({e for h in roots for _,e in topo.route(0,h)[1]});started=time.perf_counter()
    print(json.dumps(dict(stage='streaming',histories=len(histories),roots=len(roots),edges=len(edges))),flush=True)
    sampled,lookup=selected_rows(folder,'sampled',edges);print(json.dumps(dict(stage='sampled_rows_loaded',seconds=time.perf_counter()-started)),flush=True)
    belief,lookup2=selected_rows(folder,'belief',edges);assert lookup==lookup2
    # CUDA reductions match the original saved construction belief updates.
    states=states_from_rows(topo,roots,sampled,belief,lookup,0,device='cuda')
    prior=torch.load(folder/'query_inputs.pt',map_location='cpu',weights_only=False);errors=[]
    for row in prior:
        key=int(row['root']),row['particle']
        if row['seat']!=0 or key not in states:continue
        new=states[key]
        for name in ('x','y','own'):
            error=float((row[name].reshape(-1).double()-new[name].reshape(-1).double()).abs().max());errors.append(error)
            assert error<2e-6,(key,name,error)
    assert errors
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'A011_sparse_construction_beliefs.pt';torch.save(states,path)
    result=dict(passed=True,roots=len(roots),public_histories=len(histories),edges=len(edges),comparisons=len(errors),
        max_saved_input_error=max(errors),seconds=time.perf_counter()-started,bytes=path.stat().st_size,
        source='Verified original eight construction draws, never scoring draws')
    atomic_json(OUT/'sparse_belief_gate.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=16);p.add_argument('--out');a=p.parse_args()
    if a.out:OUT=Path(a.out)
    main(a.start)
