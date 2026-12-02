"""Exact prefix integration between two explicit frozen policy blocks.

The existing integration arithmetic is unchanged. Only the action provider and
coverage test differ from D1. Every unresolved branch remains in the tail.
"""
import torch
from scripts.pbs_exact_opening import ExactOpening


class FixedRows:
    def __init__(self,blocks,device):self.blocks,self.device=blocks,device
    def covers(self,history):return self.blocks[history.bit_count()%2].covers(history)
    def rows(self,histories):
        result=[None]*len(histories)
        for seat in (0,1):
            ids=[i for i,h in enumerate(histories) if h.bit_count()%2==seat]
            if not ids:continue
            hs=[histories[i] for i in ids];block=self.blocks[seat]
            rows=block.rows_many(hs) if hasattr(block,'rows_many') else torch.stack([block.rows(h) for h in hs])
            for i,row in zip(ids,rows):result[i]=row
        return torch.stack(result).to(self.device).double()


class FixedOpening(ExactOpening):
    def safe(self,history):return self.rows.covers(history)
    def d1(self,histories,reaches):
        # Interface hook only: this is the actual other fixed policy, not D1.
        return self.rows.rows(histories),None
