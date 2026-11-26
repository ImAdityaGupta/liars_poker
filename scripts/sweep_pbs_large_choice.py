"""Finite isolated subprocess sweep of frontier chunks and later-root batches."""
import argparse,json,subprocess,sys
from scripts.benchmark_pbs_large_choice import OUT
from scripts.control_pbs_leaf_study import atomic,utc

def main(a):
    if a.kind=='opening':
        jobs=[(f'frontier_{n}', ['--graph','--leaf-rows',str(n)]) for n in (4096,16384,65536,262144)]
    elif a.kind=='hand':
        jobs=[(f'handtile_{n}', ['--graph','--leaf-rows','65536','--hand-tile',str(n)]) for n in (8,16,32,64)]
    else:
        jobs=[(f'later_batch_{n}', ['--graph','--depth','2','--last','20','--extra','65536',
                                  '--batch',str(n),'--leaf-rows','16384','--protected','0']) for n in (1,4,16,32)]
    result=[]
    for name,args in jobs:
        with (OUT/(name+'.log')).open('w') as f:
            p=subprocess.run([sys.executable,'-m','scripts.benchmark_pbs_large_choice',
                '--name',name,'--updates','32','--fast-tree',*args],stdout=f,stderr=subprocess.STDOUT)
        row=dict(name=name,exit=p.returncode)
        if p.returncode==0:
            metrics=json.loads((OUT/(name+'.json')).read_text())
            row.update({k:v for k,v in metrics.items() if k!='root_policy'})
            row['root_updates_per_second']=metrics['batch']/metrics['seconds_per_update']
        result.append(row);atomic(OUT/(a.kind+'_sweep.json'),dict(utc=utc(),results=result))
        print(json.dumps(row),flush=True)
        if p.returncode:break

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['opening','later','hand']);main(p.parse_args())
