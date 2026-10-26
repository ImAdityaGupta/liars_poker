"""Arithmetic checks for the new allocation controls; no game simulation."""
from cfr69_screen_allocation import ratio_roots

for ratio in (10,30):
    roots=ratio_roots(8_000_000,ratio,[2.3,200],[.17,5.5],8_000_000)
    assert abs(roots[0]/roots[1]-ratio)<.002
    assert abs(2.3*roots[0]+200*roots[1]-8_000_000)<150
roots=ratio_roots(100_000_000,30,[2.3,200],[100,5.5],8_000_000)
assert roots[0]<=60000 and abs(roots[0]/roots[1]-30)<.002
print('Root-ratio and record-budget checks passed.')
