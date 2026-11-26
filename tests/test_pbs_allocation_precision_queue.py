from scripts.queue_pbs_allocation_precision import ORDER, next_batch


def test_finish_192_then_rotate_in_64s_forever():
    counts = dict(c2_uniform4=[192, 192], deviation=[192, 192], deviation_cost=[174, 174], adaptive_equal_c2=[174, 174])
    assert next_batch(counts) == dict(candidate='adaptive_equal_c2', target=192)
    counts['adaptive_equal_c2'] = [192, 192]
    for target in range(256, 2049, 64):
        for name in ORDER:
            assert next_batch(counts) == dict(candidate=name, target=target)
            counts[name] = [target, target]
    assert 'c2_uniform4' in counts


def test_interrupted_batch_keeps_target_and_handles_unequal_seats():
    counts = {n:[256, 256] for n in ORDER}
    counts['adaptive_equal_c2'] = [287, 286]
    pending = dict(candidate='adaptive_equal_c2', target=320)
    assert next_batch(counts, pending) == pending
    counts['adaptive_equal_c2'] = [320, 320]
    assert next_batch(counts, pending) == dict(candidate='c2_uniform4', target=320)


def test_c2_priority_catches_up_before_rotating():
    counts = dict(c2_uniform4=[192, 192], deviation=[490, 489], deviation_cost=[448, 448], adaptive_equal_c2=[448, 448])
    pending = dict(candidate='c2_uniform4', target=512)
    assert next_batch(counts, pending) == pending
    counts['c2_uniform4'] = [512, 512]
    assert next_batch(counts, pending) == dict(candidate='adaptive_equal_c2', target=512)


def test_removed_candidate_is_not_resumed_or_selected():
    assert ORDER == ('c2_uniform4', 'adaptive_equal_c2')
    counts = dict(c2_uniform4=[512, 512], adaptive_equal_c2=[512, 512],
                  deviation=[504, 503], deviation_cost=[174, 174])
    pending = dict(candidate='deviation', target=512)
    assert next_batch(counts, pending) == dict(candidate='c2_uniform4', target=576)


def test_teardown_waits_even_when_process_command_disappears(monkeypatch):
    from scripts import queue_pbs_allocation_precision as q
    saved = dict(pid=1, start='123', command=['python'])
    monkeypatch.setattr(q, 'identity', lambda pid: dict(pid=pid, start='123', state='R', command=[]))
    assert not q.process_exited(saved)
    monkeypatch.setattr(q, 'identity', lambda pid: dict(pid=pid, start='123', state='Z', command=[]))
    assert q.process_exited(saved)
