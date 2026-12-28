# add near-flip grid points to pert_sweep for smoother publication fig5
import os
import numpy as np, json
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pert.py')).read().split('qf = 10.0')[0])
d = json.load(open('data/pert_sweep.json'))
have = {x['r'] for x in d}
for r in [0.44, 0.47, 0.53, 0.56, 0.62, 0.66]:
    if r in have: continue
    row = dict(r=r)
    for l in (2,3,5,10):
        y1, v1, c = solve_mode(r, 10.0, l, K=5000)
        row[f'c{l}'] = c; row[f'absy{l}'] = abs(y1)
    d.append(row)
d.sort(key=lambda x: x['r'])
json.dump(d, open('data/pert_sweep.json','w'))
print("added; grid:", [x['r'] for x in d])
