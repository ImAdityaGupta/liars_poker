"""Independently realize oracle responses at saved selection anchors."""
import argparse
import json
import torch
from scripts.pbs18_persistent import load_checkpoint, ExactCompletion
from scripts.pbs18_selection import exact_frontiers

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('checkpoints',nargs='+');a=p.parse_args()
    torch.set_num_threads(4)
    for path in a.checkpoints:
        e,_=load_checkpoint(path,'cuda',graph=False)
        exact=ExactCompletion(e.d,e.truth)
        with torch.no_grad():r=exact_frontiers(e,exact,verify=True)
        print(json.dumps(dict(checkpoint=path,root_gain_percent=[50*x for x in r['root_gain']],
                              suffix_gains_percent=(50*r['damage'].sum(1)).tolist(),
                              exact=exact.score(e),response_policy_verified=True)),flush=True)
        e.close();del exact,e
