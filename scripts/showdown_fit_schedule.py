"""Explicit, per-visit fit-recipe transitions without resetting neural training."""
import json
from pathlib import Path
import time
from liars_poker.eval.neural_snapshot_queue import atomic_json

FIT_KEYS={'regret_fixed_lr','regret_train_steps','strategy_train_steps'}

def read(path):
    return json.loads(path.read_text()) if path.exists() else {}

def prepare(run, config):
    run=Path(run)
    plan=read(run/'next_visit_fit_recipe.json')
    if not plan:return config
    updates=plan['settings']
    if set(updates)!=FIT_KEYS:raise ValueError('Only the three approved fit settings may change')
    if not 0<updates['regret_fixed_lr']<=.01 or any(not isinstance(updates[k],int) or updates[k]<1 for k in FIT_KEYS-{'regret_fixed_lr'}):
        raise ValueError('Invalid fit recipe')
    rotation=read(run.parent/'rotation.json')
    visit=rotation.get('visit',-1)
    active=read(run/'fit_recipe_transition.json')
    if not active.get('applied'):
        if visit<plan['first_visit']:return config
        gate=plan.get('gate')
        evidence={}
        if gate:
            scores=sorted((read(p) for p in (run/'sampled_evaluation').glob('*/summary.json')),key=lambda s:s.get('iteration',0))
            scores=[s for s in scores if s.get('iteration',0)>=gate['first_4m_publication'] and 'p_first' in s]
            if len(scores)<2:
                atomic_json(run/'fit_recipe_gate.json',dict(status='waiting_for_two_4m_scores',visit=visit))
                return config
            # Decide at visit boundaries using the latest pair; avoid reacting to one noisy point.
            recent=scores[-2:]
            mean=sum(1-s['p_first'] for s in recent)/2
            evidence=dict(iterations=[s['iteration'] for s in recent],mean_p2_win=mean,
                          baseline_p2_win=gate['baseline_p2_win'],margin=gate['margin'])
            if mean>gate['baseline_p2_win']+gate['margin']:
                atomic_json(run/'fit_recipe_gate.json',dict(status='retain_recipe_p2_improving',visit=visit,**evidence))
                return config
        active=dict(applied=True,settings=updates,visit=visit,time=time.time(),
                    previous={k:config[k] for k in FIT_KEYS},evidence=evidence)
        atomic_json(run/'fit_recipe_transition.json',active)
    if active['settings']!=updates:raise ValueError('Applied fit recipe differs from requested plan')
    return {**config,**updates}

def permitted_resume_changes(run, config):
    transition=read(Path(run)/'fit_recipe_transition.json')
    if not transition.get('applied'):return set()
    expected=transition.get('settings',{})
    if set(expected)!=FIT_KEYS or any(config.get(k)!=v for k,v in expected.items()):
        raise ValueError('Resume config does not match the approved fit transition')
    return FIT_KEYS
