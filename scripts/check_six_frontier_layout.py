"""Validate the full branch's constructor against the saved numerical layout."""
import json
from scripts.pbs_six_frontier_study import OUT,SOURCE,atomic
from scripts.branch_six_frontier import setup
from scripts.pbs_direct_checkpoint import numerical_layout

def main():
    meta=json.loads((SOURCE/'manifest.json').read_text())
    stream,env,actual=setup(SOURCE,SOURCE/meta['environment']['file'])
    current=numerical_layout(stream);saved=meta['extra']['numerical_layout']
    assert current==saved,'Full branch does not match the saved solver layout'
    atomic(OUT/'branch_layout_check.json',dict(passed=True,iteration=meta['iteration'],
        plans=len(stream.plans),hands=len(stream.d),claims=stream.truth.shape[-1],precision=current['precision'],
        flags=current['flags'],source_unchanged=True))
    print((OUT/'branch_layout_check.json').read_text())

if __name__=='__main__':main()
