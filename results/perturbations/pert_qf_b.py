# (stage b of pert_qf: q_f-robustness sweeps; see pert_qf_a.py header notes)
import os
import numpy as np, json, sys
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pert.py')).read().split('qf = 10.0')[0])
qf = float(sys.argv[1])
grid = [0.05,0.15,0.25,0.35,0.45,0.49,0.51,0.55,0.65,0.75,0.85,0.95,0.995,1.2]
out = {}
ok_sign, min_absy = True, 1e9
for l in [2,3,5,10]:
    cs = []
    for r in grid:
        y1, v1, c = solve_mode(r, qf, l, K=4000)
        cs.append(c); min_absy = min(min_absy, abs(y1))
        if r < 1 and abs(r-0.5) > 1e-9 and np.sign(c) != np.sign(1-2*r): ok_sign = False
    ca = cs[grid.index(0.25)]; cb = cs[grid.index(0.75)]
    out[f'l{l}'] = dict(cs=cs, anti=abs(ca+cb)/abs(ca), cont=(cs[grid.index(0.995)], cs[grid.index(1.2)]))
print(f"qf={qf}: sign(c_l)=sign(1-2r) on V branch: {ok_sign}")
print(f"        min|y(1)| over grid x l = {min_absy:.3e}  (no caustic zeros)")
for l in [2,3,5,10]:
    d = out[f'l{l}']
    print(f"        l={l}: antisym dev={d['anti']:.1e}; continuity r=1: c(0.995)={d['cont'][0]:.4f} vs c(1.2)={d['cont'][1]:.4f}")
json.dump(out, open(f'data/pert_qf_b_{int(qf)}.json','w'))
