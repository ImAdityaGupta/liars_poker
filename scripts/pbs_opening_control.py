"""CPU-only scoring controls from an exactly integrated retained opening.

The counterfactual changes the attacker to CALL after its early choices. The
defender uses its actual saved opening. Only the scoring estimator sees the
private draw; the fixed attacker and exact expectation do not.
"""
import torch


@torch.no_grad()
def prefix_call_value(state,truth,seat):
    """Conditional defender win if the attacker CALLs at its next decision.

    State is either terminal or the saved prefix after three public raises.
    For defender P2, integrate its remaining opening action before that CALL.
    This value has a known unconditional expectation from OpeningCallAttack
    when its early attacker choices match those used to generate the prefix.
    """
    if state['done']:return float(state['score'])
    history=int(state['history']);assert history.bit_count()==3
    last=history.bit_length()-1;joint=state['joint'].double()[0]
    truth=truth.double();assert last<truth.shape[-1]-1
    if seat==0:return float((joint*truth[:,:,last]).sum())
    policy=state['policy'].double()
    assert policy.shape==(truth.shape[-1]-last,truth.shape[1])
    policy=policy/policy.sum(0,keepdim=True)
    call=float((joint*(1-truth[:,:,last])*policy[0][None]).sum())
    raises=torch.einsum('xy,xyk->yk',joint,truth[:,:,last+1:])
    return call+float((raises*policy[1:].T).sum())


def residual_score(record,state,truth,seat,known_mean,control=None):
    z=prefix_call_value(state,truth,seat)
    value=record['score']-z+known_mean
    if control is not None:
        value+=record['controls'][control]-state['controls'][control]
    return value
