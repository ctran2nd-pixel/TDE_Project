# Modal model of a tidal disruption: n = 1.5 polytrope, beta = 1

The displacement of every fluid element is written in a fixed set of shapes,

    x(a, t) = a + sum_alpha c_alpha(t) xi_alpha(a),

where `a` is the position in the unperturbed star and the `xi_alpha` are stellar oscillation
eigenfunctions (plus a few toroidal fields). The coefficients obey

    M c'' = F_pressure(c) + F_self-gravity(c) + F_tide(c, t),     M_ab = int xi_a . xi_b dm,

with the full nonlinear pressure (adiabatic, P = P0 (det J)^-Gamma1) and self-gravity (FFT Poisson solve)
of the deformed star. For small c this reduces, mode by mode, to driven oscillators (pertde stage one).

Units: G = M_star = R_star = 1. One time unit is `TMIN` = 26.57 min for the Sun. M_bh/M_star = 1e6.
Energies are in units of Delta_eps = G M_bh R_star / r_t^2.

## Requirements

Python 3.11 or newer, numpy, scipy (>= 1.7), sympy, matplotlib (`pip install -r requirements.txt`;
sympy is not in `tidal_effect/requirements.txt`).

Checked with:
- Python 3.13, numpy 2.5.3, scipy 1.18.1: everything below.
- Python 3.12, numpy 1.26.4, scipy 1.13.1: mode solve, stiffness check, linear and nonlinear steps
  (same numbers to 12 digits). The full pipeline was not rerun there.
- Python 3.11: syntax check only.

## Run

    cd scripts
    python build_basis.py         # 222 s   modes of the polytrope -> work/basis_poly15.pkl (31 fields)
    python run_poly.py 64         # 471 s   runs lin, A, A2, B     -> work/runs_g64.pkl
    python analyze.py 64          #   8 s   tables vs SPH          -> work/analysis_g64.json
    python figures.py             #   6 s   figures/modal_model_vs_paper.png, why_tTDE_switch_fails.png
    python fig_vs_sph.py          #  11 s   figures/modal_vs_sph_SG_on.png (every 3.5 min)
    python fig_star_on_orbit.py   # ~4 min  figures/star_on_orbit_linear_vs_modal.png

Optional convergence checks:

    python run_convergence.py g48        # 128 s   run B with a 48^3 gravity grid
    python run_convergence.py switches   # 408 s   switch linear -> nonlinear at min det J = 0.9, 0.8, 0.7
    python run_convergence.py bigbasis   # 492 s   run B with 47 fields (builds that basis first)
    python analyze_convergence.py        #  14 s   needs g48; uses the other two if present

Times are wall-clock on a 2-core machine (the three convergence runs were run two at a time).
`64` is the number of grid points per dimension of the gravity solve.
`run_poly.py 64 --noSG` adds run D (self-gravity switched off at pericentre); the analysis and figure
scripts pick it up if it is there.

The runs in `run_poly.py`:

| run | what it is |
|---|---|
| lin | linear modes only, from 10 r_t (pertde stage one) |
| A   | linear until pertde's t_TDE (+18.56 min), then nonlinear |
| A2  | linear until min det J = 0.5 (-8.5 min), then nonlinear |
| B   | nonlinear from -90 min: the reference run |

## Files

| file | content |
|---|---|
| `modal/modes.py` | background star (Lane-Emden polytrope; MESA readers) and the oscillation-mode solver |
| `modal/basis.py` | modes -> 3D vector fields xi_alpha(a) with analytic gradients; toroidal and polynomial fields |
| `modal/engine.py` | quadrature points, mass matrix, pressure force, FFT self-gravity, tidal force |
| `modal/orbit.py` | parabolic orbit, tidal tensor, unit constants |
| `modal/linear_stage.py` | linear driven oscillators in the same basis |
| `modal/run.py` | RK4 time stepping, equal-mass energy sampler, kappa_1 |
| `data/sph_fig2_curves.json` | SPH curves read from the vector graphics of Fig. 2 (1M particles) and Fig. 4 (1M, 16M, 128M) of Fancher, Coughlin & Nixon (2023) |
| `data/cubic_model_curves.json` | dM/d eps of the cubic model, for the comparison columns only |
| `expected/` | printed tables and figures from the run described here |

## What this copy gives (run B, mass misplaced against the 1M-particle SPH, 100 bins on +-1.5)

| | 0 min | 17.5 min | 35 min |
|---|---|---|---|
| B, 31 fields, 64^3 | 0.017 | 0.032 | 0.035 |
| B, 48^3 | 0.017 | 0.032 | 0.035 |
| B, 47 fields | 0.017 | 0.029 | 0.032 |
| switch at det J = 0.8 (-26 min) | 0.018 | 0.030 | 0.033 |
| switch at det J = 0.5 (-8.5 min) | 0.066 | 0.045 | 0.048 |
| linear modes only | 0.116 | 0.106 | 0.143 |
| pertde freeze at t_TDE | 0.213 | 0.388 | 0.464 |

Central height / rms width of run B: 1.085 / 0.299, 0.754 / 0.425, 0.630 / 0.501
(SPH: 1.107 / 0.298, 0.747 / 0.422, 0.618 / 0.497). Full tables are in `expected/`.

## Differences from the first version (20 November 2026)

The package has since been extended for the MESA main-sequence star. Two of those changes touch the
polytrope path:

1. The pressure force is written with the cofactor matrix of J, which stays finite when det J passes
   through 0. Before, it used J^-1.
2. Radial derivatives of the mode profiles come from the oscillation equations themselves, not from
   numerical differentiation; the centre is regularised only inside r < 0.003.

Effect, measured by rerunning everything:
- Runs B, A2, the 48^3 run, the 47-field run and the three switch runs: coefficients agree with the
  old results to 3e-7 up to +35 min. All numbers in the table above are unchanged.
- Run B after its first surface fold (+38 min): coefficients differ by 2e-5 (42 min), 4e-4 (56 min),
  3e-3 (70 min).
- Run A (switch at t_TDE) is different. It starts from a state where 4% of the mass is folded. The old
  code blew up from there (42% of the mass folded within 3 min; 0.47 misplaced at 35 min). This code
  unfolds the star and keeps running: 0.14 to 0.22 misplaced between 21 and 35 min. That is no better
  than linear modes only (0.11 to 0.14), and 4 times worse than run B.

## Changing the setup

- Impact parameter: `BETA` in `run_poly.py` (`Orbit(beta)` elsewhere).
- Polytropic index: `Background.polytrope(n)` in `build_basis.py` and in every script that builds `bg`.
- pertde threshold: `GAMMA` in `run_poly.py` (0.3407 puts t_TDE at pericentre for beta = 0.9).
- Time step: `dt_max` of `nonlinear_run` (0.02). Pressure cap: `det_floor` (0.05).

Only n = 1.5, beta = 1 has been checked against a hydrodynamic simulation. `analyze.py` and the figure
scripts compare with Fig. 2 of the paper, so they apply to that case only.

`engine.py` also contains options used for the main-sequence star (piecewise radial quadrature, exact
background gravity with the FFT used only for the change, a dense deposit sample, pressure switched off
in folded elements). The polytrope scripts leave them at their defaults (off).
