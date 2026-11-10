"""Apply publication interval requests only after finishing the pending boundary."""
import json
from pathlib import Path


def requested_interval(run, current):
    path = Path(run)/'publication_interval.json'
    if not path.exists():
        return current
    value = json.loads(path.read_text())['iterations']
    if type(value) is not int or value < 1:
        raise ValueError('Publication interval must be a positive integer')
    return value
