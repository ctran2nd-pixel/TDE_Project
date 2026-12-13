"""Step 3. Compare the modal model with the paper's SPH Fig. 2, the cubic model, linear theory and pertde's freeze.

    python analyze.py [ngrav=64]
"""
import sys, json, pickle, numpy as np
from _paths import WORK, OUT, BASIS, BASIS_BIG, SPH, CUBIC
from modal.modes import Background
from modal.orbit import Orbit, TMIN
from modal.run import EnergySampler, kappa1

NG = int(sys.argv[1]) if len(sys.argv) > 1 else 64
res = pickle.load(open(f'{WORK}/runs_g{NG}.pkl', 'rb'))
bg = Background.polytrope(1.5, npts=3000)
B = pickle.load(open(BASIS, 'rb')); basis = B['basis']
S = EnergySampler(bg, basis, npow=18)
orb = Orbit(1.0)
P = json.load(open(SPH))
eps_p = np.array(P['eps']); TIMES = P['times_min']
CUB = json.load(open(CUBIC)); eps_c = np.array(CUB['eps'])

EDG = np.linspace(-1.5, 1.5, 101); EC = 0.5 * (EDG[1:] + EDG[:-1]); DEB = EDG[1] - EDG[0]


def rebin(e_src, f_src):
    """average a fine curve onto the coarse 100-bin grid"""
    out = np.zeros(len(EC))
    for k in range(len(EC)):
        m = (e_src >= EDG[k]) & (e_src < EDG[k + 1])
        out[k] = f_src[m].mean() if m.any() else 0.0
    return out


def hist(e):
    h, _ = np.histogram(e, bins=EDG); return h / len(e) / DEB


def mis(f1, f2):
    return 0.5 * np.abs(f1 - f2).sum() * DEB


def stats(f):
    M = f.sum() * DEB; mu = (f * EC).sum() * DEB / M; x = EC - mu
    rms = np.sqrt((f * x * x).sum() * DEB / M)
    h = f[np.abs(x) < 0.1].mean()
    return h, rms


def state(run, tmin):
    R = res[run]; i = np.argmin(abs(R['t'] * TMIN - tmin))
    if abs(R['t'][i] * TMIN - tmin) > 0.05:
        return None
    return R['c'][i], R['cd'][i], R['cdd_int'][i], R['mindet'][i], R['foldmass'][i]


def lin_state(tmin):
    L = res['lin']; t = tmin / TMIN
    c = np.array([np.interp(t, L['t'], L['c'][:, a]) for a in range(L['c'].shape[1])])
    cd = np.array([np.interp(t, L['t'], L['cd'][:, a]) for a in range(L['c'].shape[1])])
    return c, cd


out = dict(times=TIMES, EC=EC.tolist(), sph_SG=[], sph_noSG=[], cubic=[], cubic_noSG=[], lin=[], freeze=[],
           freeze_u=[], t_tde=res['t_tde'] * TMIN, t_sw=res['t_sw'] * TMIN)
RUNS = [r for r in ('A', 'A2', 'B', 'D') if r in res]
for run in RUNS:
    out[run] = []; out[run + '_k1'] = []; out[run + '_fold'] = []
c_t, cd_t = res['c_tde'], res['cd_tde']
o_tde = orb(res['t_tde'])
f_freeze = hist(S.eps_exact_frozen(o_tde, c_t))
f_freeze_u = hist(S.eps(o_tde, c_t, cd_t, include_u=True))
for k, tm in enumerate(TIMES):
    out['sph_SG'].append(rebin(eps_p, np.array(P['SG'][k])).tolist())
    out['sph_noSG'].append(rebin(eps_p, np.array(P['noSG'][k])).tolist())
    ic = np.argmin(abs(np.array(CUB['runs']['early']['t']) - tm))
    out['cubic'].append(rebin(eps_c, np.array(CUB['runs']['early']['f'][ic])).tolist())
    ic = np.argmin(abs(np.array(CUB['runs']['noSG']['t']) - tm))
    out['cubic_noSG'].append(rebin(eps_c, np.array(CUB['runs']['noSG']['f'][ic])).tolist())
    o = orb(tm / TMIN)
    c, cd = lin_state(tm)
    out['lin'].append(hist(S.eps(o, c, cd)).tolist())
    out['freeze'].append(f_freeze.tolist()); out['freeze_u'].append(f_freeze_u.tolist())
    for run in RUNS:
        st = state(run, tm)
        if st is None:
            out[run].append(None); out[run + '_k1'].append(None); out[run + '_fold'].append(None); continue
        c, cd, cdd, md, fm = st
        e = S.eps(o, c, cd); ed = S.eps_dot(o, cdd)
        out[run].append(hist(e).tolist()); out[run + '_k1'].append(kappa1(e, ed) / TMIN)
        out[run + '_fold'].append(fm)

# linear-only for t < t_TDE is what run A uses; build the "pertde-style" A curve: linear before t_TDE
json.dump(out, open(f'{WORK}/analysis_g{NG}.json', 'w'))

print(f't_TDE = {out["t_tde"]:.2f} min ; early switch (min det J = 0.5) at {out["t_sw"]:.2f} min')
HAS_D = 'D' in RUNS
print('mass misplaced vs SPH (1M particles, Fig. 2 left' + ('; D vs right panel):' if HAS_D else '):'))
print(' t[min]   linear   freeze   A(tTDE)  A2(det)  B(full)  cubic' + ('  |  D(noSG)  cubic_noSG' if HAS_D else ''))
for k, tm in enumerate(TIMES):
    sg = np.array(out['sph_SG'][k]); ns = np.array(out['sph_noSG'][k])
    row = [mis(sg, np.array(out['lin'][k])), mis(sg, f_freeze)]
    for run in ('A', 'A2', 'B'):
        row.append(mis(sg, np.array(out[run][k])) if out[run][k] is not None else np.nan)
    row.append(mis(sg, np.array(out['cubic'][k])))
    line = f' {tm:5.1f}  ' + '  '.join(f'{v:7.3f}' for v in row)
    if HAS_D:
        row2 = [mis(ns, np.array(out['D'][k])) if out['D'][k] is not None else np.nan, mis(ns, np.array(out['cubic_noSG'][k]))]
        line += '  | ' + '  '.join(f'{v:7.3f}' for v in row2)
    print(line)
print('central height / rms width:')
for k, tm in enumerate(TIMES):
    hs = stats(np.array(out['sph_SG'][k])); hb = stats(np.array(out['B'][k])) if out['B'][k] else (np.nan, np.nan)
    hc = stats(np.array(out['cubic'][k])); hl = stats(np.array(out['lin'][k]))
    print(f' {tm:5.1f}  SPH {hs[0]:.3f}/{hs[1]:.3f}   B {hb[0]:.3f}/{hb[1]:.3f}   cubic {hc[0]:.3f}/{hc[1]:.3f}   linear {hl[0]:.3f}/{hl[1]:.3f}')
print('kappa_1 [1/min] (run B):', [round(float(v), 4) if v is not None else None for v in out['B_k1']])
print('folded mass (B):', [float(v) if v is not None else None for v in out['B_fold']])
