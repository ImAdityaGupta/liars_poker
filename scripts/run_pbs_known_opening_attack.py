import os,sys,json,time,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_surrogate_attacker import load_opening_mean
from scripts.pbs_known_opening_attack import KnownOpeningAttack
from scripts.run_pbs_surrogate_audit import SOURCE,OUT
from scripts.run_pbs30 import atomic_json


def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());print(json.dumps(v),flush=True)


def main():
    torch.set_num_threads(2);d,t,c=game55('cpu');result={}
    for tag in ('A011','GSG'):
        topo,mean,meta=load_opening_mean(SOURCE/'preserved_openings'/tag);result[tag]={}
        for seat in (0,1):
            engine=KnownOpeningAttack(topo,mean,d,t,seat);r=engine.solve(log=log)
            result[tag][str(seat)]=r;atomic_json(OUT/'known_opening_attack.json',result);log(target=tag,**r)
            del engine;gc.collect()
        del topo,mean,meta;gc.collect()


if __name__=='__main__':main()
