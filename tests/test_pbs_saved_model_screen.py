import torch
from scripts.screen_pbs_saved_models import feature_indices,select_groups


def test_input_ablations_keep_call_and_common_summaries():
    both=set(feature_indices(69,246,'both').tolist())
    factors=set(feature_indices(69,246,'factors_only').tolist())
    marginals=set(feature_indices(69,246,'marginals_only').tolist())
    assert len(both)==1602 and len(factors)==len(marginals)==1110
    assert both-factors==set(range(618,1110))
    assert both-marginals==set(range(72,564))
    assert set(range(1110,1602))<=factors&marginals
    assert set(range(564,618))<=factors&marginals


def test_split_keeps_symmetry_related_duplicate_groups_held_out():
    n=120;p=torch.linspace(.01,.99,n)
    x=torch.stack((p,1-p),1);y=torch.stack((1-p/2,p/2),1)
    data=dict(last=torch.arange(n)%10,actor=torch.zeros(n,dtype=torch.long),
        x=x,y=y,birth=torch.ones(n,dtype=torch.long),validation=torch.arange(n)%2==0)
    # The extra record is a seat-swapped copy of a held-out PBS, carrying an
    # incorrect training flag. Grouping must still keep that PBS out of train.
    extra={'last':data['last'][:1],'actor':torch.ones(1,dtype=torch.long),
        'x':y[:1],'y':x[:1],'birth':torch.full((1,),2),'validation':torch.tensor([False])}
    data={k:torch.cat((v,extra[k])) for k,v in data.items()}
    splits,audit=select_groups(data,[30,10,10],91)
    assert 0 not in splits[0] and n not in splits[0]
    assert audit['disjoint_groups'] and audit['selected']==[30,10,10]
