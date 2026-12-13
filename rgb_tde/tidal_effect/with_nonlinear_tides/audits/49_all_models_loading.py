"""Independent full bundled-model and mode-selector coverage audit."""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'PerTDE-binary'
sys.path.insert(0, str(ROOT))
from binary_tides import Star, BinaryTideCalculator


def main():
    manifest = json.loads((ROOT/'data/manifest.json').read_text())
    entries = manifest['models']
    assert len(entries) == 25
    assert sum(row['n_modes'] for row in entries) == 794
    assert {row['file'] for row in entries} == {p.name for p in (ROOT/'data').glob('*.npz')}
    reference = Star.load('MAMS0p15Msun', modes='f')
    results = []
    max_norm_error = max_N_error = max_D_error = max_lambda_error = 0.0
    negative_D = zero_D = 0
    empty_g = []
    calls = 0
    trap = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    for row in entries:
        name = row['name']
        full = Star.load(name)
        assert full.n_pg.tolist() == row['mode_orders']
        assert len(full.omega) == row['n_modes']
        assert len(full.r) == row['n_radial']
        assert np.all(np.diff(full.r) >= 0)
        assert np.count_nonzero(np.diff(full.r) == 0) == row['radial_interface_duplicates']
        assert len(set(full.n_pg)) == len(full.n_pg)
        negative_D += int(np.count_nonzero(full.D < 0))
        zero_D += int(np.count_nonzero(full.D == 0))
        recalculated_N = full.radius**3/full.mass * trap(
            full.rho*full.r**2*(full.xi_r**2+6*full.xi_h**2), full.r, axis=1)
        recalculated_D = full.radius**3/full.mass * trap(
            full.rho*full.r**3*(full.xi_r+3*full.xi_h), full.r, axis=1)
        assert np.allclose(recalculated_N, full.N, rtol=2e-14, atol=0)
        assert np.allclose(recalculated_D, full.D, rtol=1e-8, atol=1e-16)
        max_N_error = max(max_N_error, float(np.max(abs(recalculated_N/full.N-1))))
        max_D_error = max(max_D_error, float(np.max(abs(recalculated_D-full.D))))
        max_norm_error = max(max_norm_error, float(np.max(abs(4*np.pi*full.N-1))))
        selections = {}
        for selector in ('all', 'f', 'g', 'p', 'none'):
            star = Star.load(name, modes=selector)
            count, nr = len(star.omega), len(star.r)
            assert all(a.shape == (count,) for a in (star.omega, star.n_pg, star.N, star.D))
            assert star.xi_r.shape == star.xi_h.shape == (count, nr)
            assert star.r.shape == star.rho.shape == (nr,)
            assert all(np.all(np.isfinite(a)) for a in (
                star.omega, star.N, star.D, star.r, star.rho, star.xi_r, star.xi_h))
            assert np.all(star.omega > 0) and np.all(star.N > 0)
            assert np.all(star.rho >= 0)
            expected_mask = {'all': np.ones(len(full.omega), bool),
                             'f': full.n_pg == 0, 'g': full.n_pg < 0,
                             'p': full.n_pg > 0, 'none': np.zeros(len(full.omega), bool)}[selector]
            for attr in ('omega', 'n_pg', 'N', 'D', 'xi_r', 'xi_h'):
                assert np.array_equal(getattr(star, attr), getattr(full, attr)[expected_mask])
            lam = float((16*np.pi/15)*star.mass*star.radius**2 * np.sum(
                star.D**2/(star.N*star.omega**2)))
            k2 = 1.5*lam/star.radius**5
            assert np.isclose(star.lambda_static, lam, rtol=1e-14, atol=0)
            assert np.isclose(star.k2, k2, rtol=1e-14, atol=0)
            if lam:
                max_lambda_error = max(max_lambda_error, abs(star.lambda_static/lam-1))
            if selector == 'all':
                assert np.isclose(k2, row['k2_sum'], rtol=1e-13, atol=0)
            if selector == 'f':
                assert count == 1
                assert np.isclose(k2, row['k2_f'], rtol=1e-13, atol=0)
            if selector == 'g' and not count:
                empty_g.append(name)
            calc = BinaryTideCalculator(star, reference)
            R = 12*(star.radius+reference.radius)*np.array([.8, .48, .36])
            V = np.sqrt(calc.total_mass/np.linalg.norm(R))*np.array([-.6, .64, .48])
            states = [calc.initial_state(R, V, kind) for kind in ('zero', 'adiabatic')]
            for y in states:
                assert y.shape == (6+10*(count+len(reference.omega)),)
                derivative = calc.rhs(0, y)
                assert derivative.shape == y.shape and np.all(np.isfinite(derivative))
                calls += 1
            diagnostics = calc.diagnostics(np.array([0., 0.]), np.column_stack(states))
            assert all(np.all(np.isfinite(a)) for a in diagnostics.values())
            assert diagnostics['E_total'].shape == (2,)
            selections[selector] = {'n_modes': count, 'lambda_static': lam, 'k2': k2,
                                    'state_dimension': calc.size}
        assert sum(selections[s]['n_modes'] for s in ('f', 'g', 'p')) == len(full.omega)
        assert np.isclose(sum(selections[s]['lambda_static'] for s in ('f', 'g', 'p')),
                          full.lambda_static, rtol=1e-14, atol=0)
        results.append({'name': name, 'n_radial': len(full.r), 'selections': selections})
    report = {'status': 'PASS', 'n_models': len(entries), 'n_modes': 794,
              'n_model_selector_combinations': len(entries)*5, 'rhs_calls': calls,
              'n_signed_negative_D': negative_D, 'n_zero_D': zero_D,
              'empty_g_models': empty_g, 'max_abs_4piN_minus_1': max_norm_error,
              'max_relative_N_reconstruction_error': max_N_error,
              'max_absolute_D_reconstruction_error': max_D_error,
              'max_relative_lambda_reconstruction_error': max_lambda_error,
              'models': results}
    Path(__file__).with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'models'}, indent=2))


if __name__ == '__main__':
    main()
