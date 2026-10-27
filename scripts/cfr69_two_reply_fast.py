"""Exact shortcuts for the frozen D1 attacker; no depth/sample reduction."""
import numpy as np
from scripts.cfr69_neural_suffix_policy import SuffixBR


class ExactShortcutBR(SuffixBR):
    def _fetch(self,hids):
        # A final-claim opponent has exactly one legal action, CALL.
        for hid in dict.fromkeys(map(int,hids)):
            if hid.bit_length()==self.k and hid not in self._probs:
                row=np.zeros((self.n,self.k+1),np.float32);row[:,0]=1
                self._probs.put(hid,row)
        super()._fetch(hids)

    def depth_one_choices_many(self,histories,hands,seat,history_batch_size=32):
        histories=np.asarray(histories,dtype=object);hands=np.asarray(hands,dtype=np.int64)
        if not len(hands):return np.empty(0,np.int16)
        # Load only ancestors first. A provably winning CALL does not require
        # any network evaluation at candidate raises. Test support, not a
        # floating-point value threshold, so small positive masses are retained.
        groups={}
        for i,hid in enumerate(histories):groups.setdefault(int(hid),[]).append(i)
        needed=[]
        for hid in groups:
            ancestor=hid
            while ancestor:
                prev=ancestor^(1<<(ancestor.bit_length()-1))
                if (prev.bit_count()&1)!=seat:needed.append(prev)
                ancestor=prev
        self._fetch(needed)
        keep=np.ones(len(hands),bool)
        for hid,indices in groups.items():
            if not hid:continue
            if hid.bit_length()==self.k:keep[indices]=False;continue
            hs=hands[indices]
            support=(self.blockers[hs]>0)&(self._reach(hid,seat)[None,:]>0)
            can_be_true=(support & (self._true[hs,:,hid.bit_length()-1]>0)).any(1)
            keep[np.asarray(indices)[~can_be_true]]=False
        self.shortcut_requested=getattr(self,'shortcut_requested',0)+len(hands)
        self.shortcut_calls=getattr(self,'shortcut_calls',0)+int((~keep).sum())
        result=np.full(len(hands),-1,np.int16)
        if keep.any():result[keep]=super().depth_one_choices_many(histories[keep],hands[keep],seat,history_batch_size)
        return result
