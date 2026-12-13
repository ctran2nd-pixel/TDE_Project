"""Sample the displacement gradient of saved quadrupole-mode trajectories.

This diagnoses, but does not prove, validity of linear stellar hydrodynamics.
Run from any directory. Only the first star is sampled for the equal-star demos.
"""
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if not (ROOT / "binary_tides.py").is_file():
    ROOT = ROOT / "PerTDE-binary"
sys.path.insert(0, str(ROOT))
from binary_tides import BASIS, Star, TIME_SI


def directions(count=384):
    z = 1 - 2 * (np.arange(count) + 0.5) / count
    phi = np.arange(count) * np.pi * (3 - np.sqrt(5))
    return np.column_stack((np.sqrt(1-z*z)*np.cos(phi),
                            np.sqrt(1-z*z)*np.sin(phi), z))


def gradient(x, A, B, Ap, Bp, n):
    """d xi_i / d physical_r_j, for xi=Rstar*[n.C.n*n+2*B.n]."""
    C, Cp = A - 2*B, Ap - 2*Bp
    cn = np.einsum('rij,dj->rdi', C, n)
    c = np.einsum('rdi,di->rd', cn, n)
    cp = np.einsum('di,rij,dj->rd', n, Cp, n)
    radial = cp[..., None] * n[None, :, :] + 2*np.einsum('rij,dj->rdi', Bp, n)
    projection = np.eye(3)[None, :, :] - np.einsum('di,dj->dij', n, n)
    angular = (c[..., None, None] * np.eye(3)
               + 2*np.einsum('di,rdj->rdij', n, cn) + 2*B[:, None, :, :])
    return (np.einsum('rdi,dj->rdij', radial, n)
            + np.einsum('rdik,dkj->rdij', angular, projection)/x[:, None, None, None])


def verify_gradient():
    rng = np.random.default_rng(36)
    matrices = rng.normal(size=(4, 3, 3))
    matrices = (matrices+matrices.transpose(0, 2, 1))/2
    position = np.array([.21, -.33, .4])
    x = np.linalg.norm(position)
    n = position/x
    a0, a1, b0, b1 = matrices
    A, Ap = x*a0+x*x*a1, a0+2*x*a1
    B, Bp = x*b0+x**3*b1, b0+3*x*x*b1
    analytic = gradient(np.array([x]), A[None], B[None], Ap[None], Bp[None], n[None])[0, 0]
    def displacement(position):
        x = np.linalg.norm(position)
        n = position/x
        A, B = x*a0+x*x*a1, x*b0+x**3*b1
        return n@(A-2*B)@n*n + 2*B@n
    step = 1e-6
    fd = np.column_stack([(displacement(position+step*e)-displacement(position-step*e))/(2*step)
                          for e in np.eye(3)])
    error = float(np.max(np.abs(analytic-fd)))
    if error > 1e-8:
        raise AssertionError(error)
    return error


def summarize(star, q_tensor, selected, edge_order=2, angular_count=384):
    x = star.r[selected]
    rho = star.rho[selected]
    xir, xih = star.xi_r[:, selected], star.xi_h[:, selected]
    # Differentiate on a grid including the central zero before excluding x=0.
    dxir = np.gradient(xir, x, axis=1, edge_order=edge_order)
    dxih = np.gradient(xih, x, axis=1, edge_order=edge_order)
    nonzero = x > 0
    x, rho = x[nonzero], rho[nonzero]
    A = np.einsum('kr,kij->rij', xir[:, nonzero], q_tensor)
    B = np.einsum('kr,kij->rij', xih[:, nonzero], q_tensor)
    Ap = np.einsum('kr,kij->rij', dxir[:, nonzero], q_tensor)
    Bp = np.einsum('kr,kij->rij', dxih[:, nonzero], q_tensor)
    G = gradient(x, A, B, Ap, Bp, directions(angular_count))
    S = (G+G.transpose(0, 1, 3, 2))/2
    principal = np.max(np.abs(np.linalg.eigvalsh(S)), axis=-1)
    frobenius2 = np.sum(S*S, axis=(-1, -2))
    gradient2 = np.sum(G*G, axis=(-1, -2))
    weight = rho*x*x
    mass = np.trapezoid(weight, x)
    index = np.unravel_index(np.argmax(principal), principal.shape)
    result = {
        'max_sampled_abs_principal_strain': float(principal[index]),
        'radius_of_sampled_max_over_Rstar': float(x[index[0]]),
        'massweighted_rms_strain_frobenius': float(np.sqrt(np.trapezoid(weight*np.mean(frobenius2, axis=1), x)/mass)),
        'massweighted_rms_displacement_gradient_frobenius': float(np.sqrt(np.trapezoid(weight*np.mean(gradient2, axis=1), x)/mass)),
        'max_sampled_abs_divergence': float(np.max(np.abs(np.trace(G, axis1=-2, axis2=-1)))),
        'max_sampled_at_last_radial_grid_point': float(principal[-1].max()),
        'max_sampled_below_radius_fraction': {
            str(limit): float(principal[x < limit].max()) for limit in [.9, .99, .999, .9999]
        },
        'approx_mass_and_angle_fraction_above_strain': {
            str(limit): float(np.trapezoid(weight*np.mean(principal > limit, axis=1), x)/mass)
            for limit in [.1, .3, 1.0]
        },
        'mass_fraction_outside_radius_fraction': {
            str(limit): float(np.trapezoid(weight*(x >= limit), x)/mass) for limit in [.9, .99, .999, .9999]
        },
    }
    return result


def main():
    output = {'gradient_finite_difference_max_error': verify_gradient(),
              'angular_directions': 384,
              'scope': 'First star of the equal-star examples. Selected saved times only. Finite angular sampling, not a rigorous maximum.',
              'cases': {}}
    star = Star.load()
    count = len(star.omega)
    radial_weight = star.rho*star.r**2
    output['stellar_grid'] = {
        'radial_points': len(star.r),
        'first_positive_radius_over_Rstar': float(star.r[1]),
        'last_radius_over_Rstar': float(star.r[-1]),
        'excluded_central_mass_fraction_trapezoid_estimate': float(
            1-np.trapezoid(radial_weight[1:], star.r[1:])/np.trapezoid(radial_weight, star.r)),
    }
    norm = np.sqrt((8*np.pi/15)*star.mass*star.radius**2*star.N)
    sign = np.where(star.D < 0, -1., 1.)
    for label in ['binary', 'capture']:
        with np.load(ROOT/'results'/f'{label}.npz') as d:
            indices = {
                'minimum_saved_separation': int(np.argmin(d['diag_separation'])),
                'maximum_sampled_surface_displacement': int(np.argmax(d['diag_surface_displacement_sampled'][:, 0])),
                'maximum_mode_energy': int(np.argmax(d['diag_E_modes'][:, 0])),
            }
            records = {}
            for meaning, i in indices.items():
                u = d['y'][6:6+5*count, i].reshape(count, 5)
                q = u*(sign/norm)[:, None]
                q_tensor = np.einsum('ka,aij->kij', q, BASIS)
                record = summarize(star, q_tensor, np.arange(len(star.r)))
                record.update(index=i, time_seconds=float(d['t'][i]*TIME_SI),
                              separation_over_Rstar=float(d['diag_separation'][i]/star.radius))
                record['endpoint_order_1_max'] = summarize(star, q_tensor, np.arange(len(star.r)), edge_order=1)['max_sampled_abs_principal_strain']
                # Keep the final radial point in a coarser grid to test surface sensitivity.
                coarse = np.unique(np.r_[np.arange(0, len(star.r), 2), len(star.r)-1])
                record['every_other_grid_point_max'] = summarize(star, q_tensor, coarse)['max_sampled_abs_principal_strain']
                if label == 'capture' and meaning == 'maximum_sampled_surface_displacement':
                    record['angular_refinement_1536_directions'] = summarize(
                        star, q_tensor, np.arange(len(star.r)), angular_count=1536)
                records[meaning] = record
            output['cases'][label] = records
    destination = Path(__file__).with_suffix('.json')
    destination.write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
