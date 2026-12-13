# Reviewer 13: circular_initial_state independent numerical audit

Audited `PerTDE-binary/binary_tides.py`, specifically `circular_initial_state()`. No solver edits were made. Tests used two independently loaded `Star.load("MAMS0p15Msun", modes="all")` models, plus `f` and `none` subsets for input handling. Values below describe the source examined before any parent-agent fixes.

## Loaded model

- Each mass: 0.15 M_sun; each radius: 0.18512622710448365 R_sun.
- Contact separation: 0.3702524542089673 R_sun.
- 11 radial modes per star: n_pg = 0,1,...,10; five STF coordinates per radial mode.
- Minimum/maximum angular mode frequency: 7.039505725613217 / 82.83080456378816 in code units.
- Static deformability: 2.1204073619209625e-5; k2 = 0.14627523725951727.
- The Kepler estimate reaches 2 Omega = omega_min at separation 0.2893114604842596, inside contact. Thus the resonance guard cannot be reached with these unchanged models and a valid noncontact separation; the tested physical branch remains below resonance.

## Exact rotating solution

At phase phi, independently constructed the state

- R = r(cos(phi),sin(phi),0), V = Omega r(-sin(phi),cos(phi),0).
- u[:,0] = the returned constant axisymmetric component.
- u[:,1] = A cos(2 phi), u[:,2] = A sin(2 phi), with A = u_initial[:,1].
- p[:,1] = -2 Omega A sin(2 phi), p[:,2] = 2 Omega A cos(2 phi).
- u[:,3:5] = p[:,3:5] = 0; p[:,0] = 0.

The analytic derivative is dR/dt=V, dV/dt=-Omega^2 R, du/dt=p, and dp[:,1:3]/dt=-4 Omega^2 u[:,1:3], with all other dp components zero. This was compared directly with rhs at phases 0, 0.17, pi/4, pi/2, 2.37, pi, 5.71. Maximum block errors are max|rhs-analytic| / max|analytic| within each derivative block and then maximized over phases.

| Separation | Omega | Acceleration relative error | Mode acceleration relative error |
|---|---:|---:|---:|
| 0.4 | 2.2246734661962373 | 5.34e-16 | 5.50e-16 |
| 0.7 | 0.9363412745045638 | 3.67e-16 | 1.08e-14 |
| 1.0 | 0.5478290144720587 | 1.10e-15 | 1.26e-14 |
| 5.0 | 0.04898979784779289 | 5.87e-16 | 3.37e-12 |

The kinematic derivative blocks agree exactly by construction. The largest relative mode error occurs where the static forcing and restoring terms nearly cancel; the absolute residual is at floating-point roundoff. Signs, the factor 2 in p[:,2], and the dynamic denominator omega_n^2-4 Omega^2 are correct.

## Direct orbit integration

Integrated the r=0.4 state for three periods using solve_ivp(DOP853), rtol=2e-11, atol=2e-13, with 151 output samples. Solver succeeded with 2615 rhs evaluations.

- Maximum |r(t)/r(0)-1|: 2.8172e-12.
- Relative endpoint state error after three periods: 4.9152e-11.
- Maximum absolute change in total energy: 5.2063e-14.
- Maximum absolute component change in total angular momentum: 2.3394e-14.

This directly confirms that the returned state is periodic under the coupled backreacting rhs.

## Static limit

Compared the returned state with u_ad = -c E/(2 omega^2), and compared the reconstructed quadrupoles with Q_A = -lambda_A E_A. The relative norm difference decreases as r^-3, as expected from the omega_n^2/(omega_n^2-4 Omega^2) response factor.

| Separation | ||u-u_ad|| / ||u_ad|| | ||Q+lambda E|| / ||lambda E|| |
|---|---:|---:|
| 1 | 2.14944e-2 | 2.14508e-2 |
| 2 | 2.62868e-3 | 2.62338e-3 |
| 5 | 1.67757e-4 | 1.67419e-4 |
| 10 | 2.09661e-5 | 2.09238e-5 |
| 30 | 7.76503e-7 | 7.74937e-7 |
| 100 | 2.09656e-8 | 2.09233e-8 |

The orbital rate approaches the independently derived static result

Omega_static^2 = (M1+M2)/r^3 + 9/(mu r^8) sum_A M_B^2 lambda_A.

The fractional difference (Omega^2-Omega_static^2)/Omega_Kepler^2 is 7.09e-6 at r=1, 2.71e-8 at r=2, 1.77e-11 at r=5, and 6.92e-14 at r=10. At still wider separation the fixed absolute root tolerance and floating-point resolution dominate this tiny difference.

## Root handling and input findings

### Finding 1: endpoint root incorrectly rejected

With both loaded 0.15 M_sun/all models, separations 1e4 and 1e5 R_sun incorrectly raise `ValueError("No weak-tide circular root on the selected branch")`. At such weak coupling, residual(kepler) rounds to exactly zero. The current product test `residual(kepler)*residual(upper) >= 0` rejects a valid root at the bracket endpoint. The same generic failure can affect explicitly zero couplings while retaining a nonempty mode list.

Recommended correction: accept an endpoint whose residual is zero (or within a documented physically scaled tolerance), then perform the sign-change test. Check the root_scalar result's `converged` status and finite root before constructing a state.

### Finding 2: nonfinite separation accepted

`circular_initial_state(np.nan)` and `circular_initial_state(np.inf)` return nonfinite states, for `all`, `f`, and `none` mode choices. The finite-separation guard only checks `separation <= contact_radius`, and comparisons with NaN do not reject input. Infinity generates a zero orbital frequency and an undefined Omega*r velocity.

Recommended correction: require a finite positive scalar separation before comparisons and power operations. The no-mode branch needs the same guard.

### Checks that passed

- Zero, negative, contact, and below-contact separations raise ValueError.
- Physical noncontact separations 1.01*contact, 0.4, 0.5, 0.6, 0.7, 0.8, 1, 1.5, 2, 5, 10, 100, and 1000 produced the weak-tide branch.
- Frequency corrections are positive: Omega/Omega_K-1 = 0.0450546 at 1.01*contact, 0.00719844 at r=0.5, and 0.000194363 at r=1.
- `modes="none"` returns the exact Kepler state and rate at finite, valid separation.
- No evidence of incorrect circular response theory or of a factor/sign error in the rhs was found.
