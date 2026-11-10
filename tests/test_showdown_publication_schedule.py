import json
import pytest
from scripts.showdown_publication_schedule import requested_interval


def test_request_and_next_round_boundary(tmp_path):
    assert requested_interval(tmp_path, 500) == 500
    (tmp_path/'publication_interval.json').write_text(json.dumps({'iterations':1000}))
    cadence = requested_interval(tmp_path, 500)
    # The current publication is finished first; do not repeat 6500 or skip 7000.
    assert (6500//cadence+1)*cadence == 7000
    assert (7000//cadence+1)*cadence == 8000


@pytest.mark.parametrize('value', [0,-1,1.5,True])
def test_invalid_interval(tmp_path,value):
    (tmp_path/'publication_interval.json').write_text(json.dumps({'iterations':value}))
    with pytest.raises(ValueError): requested_interval(tmp_path,500)
