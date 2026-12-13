from pathlib import Path
import h5py
import numpy as np
import json

ROOT = Path('/workspace/scratch/d34dd9e54b1b/inspection/PerTDE-main/star-files')
G = 6.67430e-8


def decode(x):
    x = np.asarray(x)
    if x.dtype.names and {'re', 'im'}.issubset(x.dtype.names):
        return x['re'] + 1j * x['im']
    return x


out = []
for p in sorted(ROOT.iterdir()):
    if not (p / 'summary.h5').exists():
        continue
    issues, modes = [], []
    maximag = maxdeltaomega = maxdelta_grid = maxdelta_rho = 0.
    with h5py.File(p / 'summary.h5') as f:
        s = {k: decode(f[k][()]) for k in f}
        attrs = dict(f.attrs)
    with (p / (p.name + '.mesa')).open() as f:
        header = f.readline().split()
    M_mesa, R_mesa = float(header[1]), float(header[2])
    M = float(s.get('M_star', [M_mesa])[0])
    R = float(s.get('R_star', [R_mesa])[0])
    if 'M_star' not in s or 'R_star' not in s:
        issues.append('summary omits M_star/R_star; recovered from MESA header')
    if 'M_star' in s and (np.max(np.abs(s['M_star']/M-1)) > 0 or np.max(np.abs(s['R_star']/R-1)) > 0):
        issues.append('inconsistent summary MR')
    if not np.isclose(M, M_mesa, rtol=1e-12) or not np.isclose(R, R_mesa, rtol=1e-12):
        issues.append('summary M,R disagree with MESA header')
    if not np.all(s['l'] == 2):
        issues.append('non l2 mode')
    w = s['omega'].real
    if len(np.unique(s['n_pg'])) != len(w):
        issues.append('duplicate mode order')
    if not np.all(w > 0):
        issues.append('nonpositive frequency')
    G_each = ((2*np.pi*s['freq'].real/86400)/w)**2 * R**3/M
    G_infer = np.mean(G_each)
    with h5py.File(p / 'detail.l2.n+0.h5') as f:
        x, rho = f['x'][()], f['rho'][()]
        if 'M_r' in f:
            Mr = f['M_r'][()]
        else:
            Mr = M*x**3/f['c_1'][()]
            issues.append('detail omits M_r; recovered from c_1')
    if np.any(np.diff(x) <= 0):
        issues.append('nonmonotone x')
    if np.any(np.diff(Mr) < 0):
        issues.append('nonmonotone Mr')
    if np.any(rho < 0):
        issues.append('negative density')
    for n, om in zip(s['n_pg'], s['omega']):
        fp = p / f'detail.l2.n{n:+d}.h5'
        if not fp.exists():
            issues.append('missing mode '+str(n))
            continue
        with h5py.File(fp) as f:
            if f.attrs['n_pg'] != n or f.attrs['l'] != 2:
                issues.append('wrong detail label '+str(n))
            maxdeltaomega = max(maxdeltaomega, float(abs(decode(f.attrs['omega'])-om)))
            xd, rd = f['x'][()], f['rho'][()]
            if xd.shape != x.shape:
                issues.append('different grid shape '+str(n))
                continue
            maxdelta_grid = max(maxdelta_grid, float(np.max(abs(xd-x))))
            maxdelta_rho = max(maxdelta_rho, float(np.max(abs(rd-rho))))
            xr, xh = decode(f['xi_r'][()]), decode(f['xi_h'][()])
            maximag = max(maximag, np.max(abs(xr.imag)), np.max(abs(xh.imag)), abs(om.imag))
            if not np.all(np.isfinite(xr)) or not np.all(np.isfinite(xh)):
                issues.append('nonfinite mode '+str(n))
            N = np.trapz(rd*xd**2*(abs(xr)**2+6*abs(xh)**2), xd)*R**3/M
            D = np.trapz(rd*xd**3*(xr+3*xh), xd)*R**3/M
            modes.append(dict(n=int(n), N=float(N), D=float(D.real), omega_hat=float(om.real),
                              k2=float((8*np.pi/5)*abs(D)**2/N/om.real**2)))
    calc_mass = np.trapz(4*np.pi*x**2*rho, x)*R**3
    omega_f = float(w[s['n_pg'] == 0][0])
    row = dict(star=p.name, M_g=M, R_cm=R, M_solar=M/1.9884098706980504e33, R_solar=R/6.957e10,
               nr=len(x), n_modes=len(w), min_n=int(min(s['n_pg'])), max_n=int(max(s['n_pg'])),
               freq_units=str(attrs['freq_units']), G_inferred=float(G_infer),
               G_infer_rel_variation=float(np.max(abs(G_each/G_infer-1))),
               omega_f_hat=omega_f, omega_f_s=float(omega_f*np.sqrt(G*M/R**3)),
               f_f_cpd=float(s['freq'].real[s['n_pg'] == 0][0]),
               period_f_s=float(2*np.pi/(omega_f*np.sqrt(G*M/R**3))),
               x_min=float(x[0]), x_max=float(x[-1]), density_outer=float(rho[-1]),
               Mr_outer_over_M=float(Mr[-1]/M), mass_rel_error=float(calc_mass/M-1),
               k2_sum=sum(m['k2'] for m in modes), k2_f=sum(m['k2'] for m in modes if m['n'] == 0),
               k2_g=sum(m['k2'] for m in modes if m['n'] < 0), k2_p=sum(m['k2'] for m in modes if m['n'] > 0),
               max_imag=float(maximag), max_detail_omega_diff=maxdeltaomega,
               max_grid_diff=maxdelta_grid, max_rho_diff=maxdelta_rho, issues=issues, modes=modes)
    out.append(row)

Path(__file__).with_name('05_data_values.json').write_text(json.dumps(out, indent=2))
print('stars', len(out), 'modes', sum(x['n_modes'] for x in out))
for row in out:
    print(row['star'], row['nr'], row['n_modes'], row['min_n'], row['max_n'],
          'k2=', row['k2_sum'], 'dM/M=', row['mass_rel_error'], 'issues=', row['issues'],
          'griddiff=', row['max_grid_diff'])
for row in out:
    if row['star'] in ['MAMS0p15Msun', 'MAMS1Msun']:
        print(json.dumps({k: v for k, v in row.items() if k != 'modes'}, indent=2))
        print('fmode=', [m for m in row['modes'] if m['n'] == 0])
print('maxima', {key: max(x[key] for x in out) for key in ['max_imag', 'max_detail_omega_diff', 'max_grid_diff', 'max_rho_diff']})
print('G range', min(x['G_inferred'] for x in out), max(x['G_inferred'] for x in out))
