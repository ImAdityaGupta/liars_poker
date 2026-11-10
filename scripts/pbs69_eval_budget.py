"""Fixed-count evaluation plans from independent calibration and compute credit."""
import math


def precision_count(variances,half_width_pp=1.,minimum=256,multiple=128):
    needed=max(1.96**2*float(v)/(half_width_pp/100)**2 for v in variances)
    return max(minimum,multiple*math.ceil(needed/multiple))


def plan_evaluation(training_seconds,evaluation_seconds,variances,seconds_per_seat_trajectory,
                    total_hours=10.,fraction=.2,final=False,remaining_comparisons=1):
    """Return a fixed sample count; never shrink to fit a too-short mid-pool cap.

    Throughput is whole two-seat job seconds / per-seat trajectory count.
    Reserve three quarters of total evaluation allowance for final comparisons.
    """
    allowance=total_hours*3600*fraction
    accrued=training_seconds*fraction/(1-fraction)-evaluation_seconds
    available=min(allowance-evaluation_seconds,accrued)
    if not final:available=min(available,allowance*.25-evaluation_seconds)
    available=max(0,available)/remaining_comparisons
    games=precision_count(variances)
    seconds=games*seconds_per_seat_trajectory*1.2
    return dict(games_per_seat=games,estimated_seconds=seconds,available_seconds=available,
                ready=available>=seconds,target_half_width_pp=1.,fraction=fraction)


def final_count(target,available_seconds,seconds_per_seat_trajectory,comparisons=3):
    """Fix count before observing final outcomes; throughput has a20% margin."""
    affordable=128*int(max(0,available_seconds)/(1.2*seconds_per_seat_trajectory*comparisons)/128)
    return min(target,affordable) if affordable>=256 else 0


def reserve_final(training_seconds,evaluation_seconds,wall_seconds,desired_seconds,allowance):
    # F <= (T + wall - F)/4 - E, so F <= (T + wall -4E)/5.
    # Unused progress allowance is available for the final comparisons.
    return max(0,min(desired_seconds,allowance-evaluation_seconds,
        (training_seconds+wall_seconds-4*evaluation_seconds)/5))


def midpoint_plan(training_seconds,evaluation_seconds,seconds_per_seat_trajectory,
                  now,deadline,done,total_hours=10.):
    """One fixed1024/seat B check; the old30-minute progress cap does not apply."""
    seconds=1024*seconds_per_seat_trajectory*1.2
    available=max(0,min(total_hours*3600*.2-evaluation_seconds,
                        training_seconds/4-evaluation_seconds))
    due_at=deadline-total_hours*1800
    return dict(games_per_seat=1024,estimated_seconds=seconds,available_seconds=available,
                due_at=due_at,done=done,ready=not done and now>=due_at and available>=seconds)


def continuous_plan(training_seconds,evaluation_seconds,evaluations,default_rate,now,first_at):
    """Rotate B/J/best indefinitely using earned compute, with no lifetime cap."""
    done=[r for r in evaluations if r.get('label','').endswith(('_precision_midpoint','_precision_rolling'))]
    opponent=('B','J','best')[len(done)%3]
    games=1280 if done else 1024
    matching=[r for r in done if r['opponent']==opponent]
    rate=(matching[-1]['pooled_job_seconds']/matching[-1]['requested_games_per_seat']) if matching else default_rate
    seconds=games*rate*1.2
    available=max(0,training_seconds/4-evaluation_seconds)
    last_training=done[-1]['training_seconds'] if done else 0
    due_training=last_training+7200 if done else 0
    return dict(opponent=opponent,games_per_seat=games,estimated_seconds=seconds,
        available_seconds=available,completed_checks=len(done),not_before_utc=first_at if not done else None,
        not_before_training_seconds=due_training,
        ready=available>=seconds and training_seconds>=due_training and (bool(done) or now>=first_at))
