import json
from datetime import datetime, timezone

from scripts.pbs_evaluation_eta import EvaluationEvents, evaluation_forecast


def fixture():
    return dict(server_time=10000, active=dict(round=4, training_seconds=4000),
                status=dict(kind='collection_start'),
                in_progress=dict(round=5, elapsed_seconds=500),
                training=[dict(collection=dict(seconds=700), teacher=dict(seconds=200,
                    old_refresh=dict(seconds=50)), fit=dict(seconds=50)) for _ in range(3)],
                evaluations=[dict(round=3, seconds=1000, training_seconds=3000)])


def test_gate_waits_for_whole_rounds_and_includes_evaluation():
    data = fixture()
    eta = evaluation_forecast(data)
    assert eta['gate_seconds'] == 4000
    assert eta['round'] == 7
    assert eta['start_seconds'] == 2500
    assert eta['point_seconds'] == 3500


def test_due_during_round_still_finishes_that_round():
    data = fixture()
    data['active']['training_seconds'] = 6900
    eta = evaluation_forecast(data)
    assert eta['round'] == 5
    assert eta['start_seconds'] == 500


def test_evaluation_counts_down_using_vm_time():
    data = fixture()
    data['in_progress'] = {}
    # An arbitrary VM epoch offset must not enter the remaining duration.
    eta = evaluation_forecast(data, dict(phase='evaluation_start', started=9400))
    assert eta['state'] == 'evaluating'
    assert eta['start_seconds'] == 0
    assert eta['point_seconds'] == 400


def test_first_eval_and_pause_do_not_invent_a_duration():
    data = fixture()
    data['evaluations'] = []
    assert evaluation_forecast(data)['state'] == 'warming_up'
    data['pause_requested'] = True
    assert evaluation_forecast(data)['state'] == 'unavailable'


def test_query_stage_uses_remaining_stage_and_completed_round_gate():
    data = fixture()
    data['status'] = dict(kind='query_label_progress', seconds=150, budget_seconds=350)
    data['in_progress'].update(elapsed_seconds=850, query_pass=1)
    data['active']['training_seconds'] = 6900
    eta = evaluation_forecast(data)
    assert eta['start_seconds'] == 160  # minimum one-minute batch allowance + refresh + fit


def test_event_reader_handles_restart_partial_lines_and_eval_completion(tmp_path):
    path = tmp_path / 'events.jsonl'
    start = dict(kind='evaluation_start', utc='2026-11-13T18:00:00Z')
    path.write_text(json.dumps(start) + '\n' + '{"kind":')
    events = EvaluationEvents(path)
    expected = datetime(2026, 11, 13, 18, tzinfo=timezone.utc).timestamp()
    assert events.read() == dict(phase='evaluation_start', started=expected)
    with path.open('a') as stream:
        stream.write('"evaluation_complete", "utc":"2026-11-13T19:00:00Z"}\n')
    assert events.read()['phase'] == 'evaluation_complete'
    path.write_text(json.dumps(dict(kind='paused')) + '\n')
    assert events.read()['phase'] == 'paused'
