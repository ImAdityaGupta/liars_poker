"""Check persisted later-plan anchors without rebuilding or deleting plans."""
import json
import torch
from scripts.pbs_six_frontier_study import OUT,atomic

def main():
    checked=0;aliases=[];size=0
    for p in (OUT/'plan_cache').glob('*/*/*/complete.json'):
        meta=torch.load(p.parent/'metadata.pt',map_location='cpu',weights_only=False)
        checked+=1;size+=sum(q.stat().st_size for q in p.parent.iterdir() if q.is_file())
        if int(p.parent.name)!=meta['history']:
            aliases.append(dict(path=str(p.parent),requested_anchor=int(p.parent.name),
                actual_anchor=meta['history']))
    result=dict(plans=checked,bytes=size,ancestor_aliases=aliases,
        note='An ancestor plan can cover the requested row; saving it under a descendant anchor is redundant, not a changed played strategy.')
    atomic(OUT/'cache_audit.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
