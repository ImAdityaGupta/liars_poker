"""Finish short remaining claim tails everywhere in the public search tree.

This adds actual legal actions/terminals. It does not replace them with a
separate solve, stale values, or a different continuation policy. Other leaves
and the original expansion budget are unchanged, so total work increases.
"""
from functools import lru_cache,partial
from itertools import combinations
from scripts import pbs_sog as sog
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_rectangular_search import topology_spec
from scripts.pbs_sog_call_search import DirectCallSearch


@lru_cache(maxsize=256)
def close_extensions(k,last,actor,depth,extensions,tail):
    raw=topology_spec(k,last,actor,depth,extensions)
    out=set(extensions);remaining=k-last-1
    for node in raw[6]:
        mask=raw[0][node];start=mask.bit_length();n=remaining-start
        if n>tail:continue
        for count in range(0,n,2):
            for extra in combinations(range(start,remaining),count):
                out.add(mask|sum(1<<c for c in extra))
    return tuple(sorted(out))


def closed_tree(k,last,actor,device,base_depth=2,extensions=(),*,tail):
    ex=close_extensions(k,last,actor,base_depth,tuple(sorted(extensions)),tail)
    return GSGTree(k,last,actor,device,base_depth,ex)


class CloseTailsMixin:
    def __init__(self,*args,tail=4,**kwargs):
        super().__init__(*args,**kwargs);self.tail=tail
    def solve(self,*args,**kwargs):
        original=sog.GSGTree;sog.GSGTree=partial(closed_tree,tail=self.tail)
        try:return super().solve(*args,**kwargs)
        finally:sog.GSGTree=original


class TailCallSearch(CloseTailsMixin,DirectCallSearch):pass
class TailNeuralSearch(CloseTailsMixin,sog.SOGSearch):pass
