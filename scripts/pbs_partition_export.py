"""Export one reconstructed parent, including selected two-ply children."""
from pathlib import Path
import torch
from scripts.pbs_paged_policy import save_page,suffix_export


@torch.no_grad()
def export_partition(replay,roots,folder,*,write=True):
    folder=Path(folder);parent=replay.parent;overlay=replay.overlay
    children={};overrides=None
    if overlay is not None:
        items=overlay.parent_items[replay.index]
        batch=torch.tensor([i['batch'] for i in items],device=parent.d.device)
        nodes=parent.tree.boundary[torch.tensor([i['leaf'] for i in items],device=parent.d.device)]
        reach=parent.scratch_reaches(parent.average(),*roots)
        incoming=[z[batch,nodes].clone() for z in reach]
        values=[parent.d.new_zeros(len(items),len(parent.d)) for _ in (0,1)]
        for gi,group in enumerate(overlay.groups[replay.index]):
            child=overlay.load_child(group)
            overlay.average_store.load(group['key'],child)
            ii=group['slots'];child_roots=[z[ii] for z in incoming]
            p,bounds,br=suffix_export(child,child_roots,return_br=True)
            for seat in (0,1):values[seat][ii]=br[seat]
            if write:
                meta=save_page(folder/f'child_{replay.index}_{gi}.page',dict(p=p,bounds=bounds))
                for bi,slot in enumerate(ii.cpu().tolist()):
                    children[str(items[slot]['history'])]={**meta,'row':bi}
            del p,bounds,br
        overrides=(batch,nodes,values)
    p,bounds,br=suffix_export(parent,roots,overrides=overrides,return_br=True)
    pages={}
    if write:
        for bi,history in enumerate(replay.plan['histories']):
            pages[str(history)]=save_page(folder/f'{history}.page',dict(
                p=[z[bi:bi+1] for z in p],bounds=[z[bi:bi+1] for z in bounds]))
    return dict(pages=pages,children=children,p=p,bounds=bounds,br=br)
