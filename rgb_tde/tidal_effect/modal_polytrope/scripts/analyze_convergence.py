import sys, json, pickle, numpy as np
from _paths import WORK, OUT, BASIS, BASIS_BIG, SPH, CUBIC
from modal.modes import Background
from modal.orbit import Orbit, TMIN
from modal.run import EnergySampler
bg = Background.polytrope(1.5, npts=3000)
A = json.load(open(f'{WORK}/analysis_g64.json'))
EC = np.array(A['EC']); DEB = EC[1] - EC[0]; EDG = np.append(EC - DEB / 2, EC[-1] + DEB / 2)
mis = lambda a, b: 0.5 * np.abs(np.array(a) - np.array(b)).sum() * DEB
def height(f):
    f = np.array(f); M = f.sum() * DEB; mu = (f * EC).sum() * DEB / M; return f[np.abs(EC - mu) < 0.1].mean()
orb = Orbit(1.0)
samplers = {}
def curves(run, basis_file):
    if basis_file not in samplers:
        samplers[basis_file] = EnergySampler(bg, pickle.load(open(basis_file, 'rb'))['basis'], npow=18)
    S = samplers[basis_file]; out = {}
    for k, tm in enumerate(A['times']):
        i = np.argmin(abs(run['t'] * TMIN - tm))
        if abs(run['t'][i] * TMIN - tm) > 0.05: continue
        e = S.eps(orb(tm / TMIN), run['c'][i], run['cd'][i])
        h, _ = np.histogram(e, bins=EDG); out[k] = h / len(e) / DEB
    return out
base = BASIS; big = BASIS_BIG
rows = [('B, 31 fields, grid 64^3 (reference)', {k: np.array(A['B'][k]) for k in range(11)})]
r = pickle.load(open(f'{WORK}/conv_g48.pkl', 'rb')); rows.append(('B, grid 48^3', curves(r['B'], base)))
try:
    r = pickle.load(open(f'{WORK}/conv_bigbasis.pkl', 'rb')); rows.append(('B, 47 fields', curves(r['B'], big)))
except FileNotFoundError: pass
try:
    r = pickle.load(open(f'{WORK}/conv_switches.pkl', 'rb'))
    for d in (0.9, 0.8, 0.7):
        rows.append((f'switch at det J={d} ({r[f"sw{d}_t"]*TMIN:.0f} min)', curves(r[f'sw{d}'], base)))
except FileNotFoundError: pass
rows.append(('switch at det J=0.5 (-8.5 min)', {k: np.array(A['A2'][k]) for k in range(11)}))
ks = [0, 5, 10]
print('%-38s' % 'run' + ''.join(f'  mis@{A["times"][k]:4.1f}' for k in ks) + ''.join(f'  h@{A["times"][k]:4.1f}' for k in ks))
print('%-38s' % 'SPH' + ''.join('          ' for k in ks) + ''.join(f'  {height(A["sph_SG"][k]):.3f} ' for k in ks))
for lab, C in rows:
    print('%-38s' % lab + ''.join(f'   {mis(A["sph_SG"][k], C[k]):.3f}  ' if k in C else '     -    ' for k in ks)
          + ''.join(f'  {height(C[k]):.3f} ' if k in C else '    -   ' for k in ks))
    # also difference from the reference B
print('difference from reference B (mass moved):')
for lab, C in rows[1:]:
    print('%-38s' % lab + ''.join(f'   {mis(rows[0][1][k], C[k]):.3f}  ' if k in C else '     -    ' for k in ks))
