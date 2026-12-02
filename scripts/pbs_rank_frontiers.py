"""Exact stable score order, produced in chunks without sorting every leaf."""
import numpy as np


def ranked(values,costs,cap,*,chunk=None):
    ids=np.flatnonzero((values>0)&(costs<=cap))
    chunk=chunk or min(262144,max(4096,cap//32))
    while len(ids):
        if len(ids)<=chunk:
            yield from ids[np.argsort(-values[ids],kind='stable')]
            return
        v=values[ids];threshold=np.partition(v,len(v)-chunk)[len(v)-chunk]
        higher=ids[v>threshold];ties=ids[v==threshold]
        if len(ties)==len(ids):
            yield from ids
            return
        take=chunk-len(higher);chosen=np.concatenate((higher,ties[:take]))
        # ids is ascending, so equal scores retain the original index order.
        chosen=chosen[np.argsort(-values[chosen],kind='stable')]
        yield from chosen
        last_tie=ties[take-1]
        ids=ids[(v<threshold)|((v==threshold)&(ids>last_tie))]
