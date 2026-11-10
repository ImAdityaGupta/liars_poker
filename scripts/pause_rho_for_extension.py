"""Pause only the rho continuation process tree, preserving completed blocks."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_showdown_precision_20261027 as control

if __name__ == '__main__':
    control.OUT = control.BASE/'artifacts/cfr69_rho07_extended_20261028'
    control.OUT.mkdir(exist_ok=True)
    control.pause()
    state = control.read(control.RHO/'status.json')
    state.update(error='Paused for rho07 extended CFR+; no automatic meta-loop restart.')
    control.write(control.RHO/'status.json', state)
    print(state)
