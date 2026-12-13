"""Step 1. Solve the adiabatic oscillation modes of the n = 1.5 polytrope and build the displacement basis.

31 fields:            l = 0: 4 radial modes;  l = 2: f, p1, p2, p3 (x 3 z-even harmonics);
                      l = 4: f, p1 (x 5 z-even harmonics);  toroidal l = 1 (r^0, r^2), l = 3 (r^0).
(The 47-field basis of the convergence test is built inside run_convergence.py bigbasis.)
Toroidal fields have no restoring force (no eigenfrequency), so their radial profiles are powers of r.
"""
import sys, time, pickle, numpy as np
from _paths import BASIS
from modal.modes import Background
from modal.basis import build_basis

t0 = time.time()
bg = Background.polytrope(1.5, npts=3000)
basis, spectra = build_basis(bg, {0: 4, 2: 4, 4: 2}, {1: [0, 2], 3: [0]}, w_max=14)
pickle.dump(dict(basis=basis, omegas={l: [m.omega for m in ms] for l, ms in spectra.items()}), open(BASIS, 'wb'))
print(f'{len(basis)} fields in {time.time() - t0:.0f} s')
for l, ms in spectra.items():
    lab = 'radial modes, lowest first' if l == 0 else 'n_pg = ' + str([m.n_pg for m in ms]) + ' (0 = f mode, 1.. = p modes)'
    print(f'  l = {l}: omega [sqrt(G M/R^3)] =', ' '.join(f'{m.omega:.4f}' for m in ms), '  ', lab)
