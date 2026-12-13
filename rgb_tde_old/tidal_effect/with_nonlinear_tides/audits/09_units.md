# Audit 09: dimensions and physical units

**Result:** The canonical STF oscillator model is dimensionally consistent in `G=M_sun=R_sun=1`. The GYRE `omega` column must be multiplied by `sqrt(M_star/R_star**3)` in these units. Its `freq` column is in cycles/day and must not be used as an angular frequency without `2*pi` and a time conversion. Positive modal `c` requires a sign convention when reconstructing the original displacement amplitude.

## Solar units

Use the supplied constants

\[
G=6.67430\times10^{-11}\ {\rm m^3\,kg^{-1}\,s^{-2}},\quad
M_\odot=1.988409870698051\times10^{30}\ {\rm kg},\quad
R_\odot=6.957\times10^8\ {\rm m}.
\]

Every code value is dimensionless and obtains its physical value by multiplying by its corresponding unit:

| Quantity | Unit | Numerical SI value |
|---|---|---|
| time | \(t_0=\sqrt{R_\odot^3/(GM_\odot)}\) | 1592.858465636675 s |
| velocity | \(v_0=\sqrt{GM_\odot/R_\odot}\) | 436761.9691319684 m/s |
| energy | \(E_0=GM_\odot^2/R_\odot\) | 3.793110904993860e41 J |
| angular momentum | \(J_0=M_\odot\sqrt{GM_\odot R_\odot}\) | 6.041888816118260e44 kg m²/s |
| quadrupole | \(Q_0=M_\odot R_\odot^2\) | 9.623873749189520e47 kg m² |
| canonical oscillator \(u\), modal coefficient \(c\) | \(\sqrt{M_\odot}R_\odot\) | 9.810134427819794e23 kg^(1/2) m |
| canonical oscillator velocity \(\dot u\) | \(\sqrt{M_\odot}v_0\) | 6.158823674204240e20 kg^(1/2) m/s |

In addition, angular frequency has unit `1/t0`, the tidal tensor has unit `1/t0**2`, and tidal deformability has unit `R_sun**5/G`. The energy unit is 3.793110904993860e48 erg. A solar time unit is 0.01843586187079485 days.

## GYRE and overlap data

GYRE returns dimensionless angular frequency

\[
\widehat\omega_n=\omega_{n,\rm phys}\sqrt{R_*^3/(GM_*)}.
\]

Thus the new solver must use

\[
\omega_{n,\rm code}=\widehat\omega_n\sqrt{m_*/r_*^3},\qquad
m_*=M_*/M_\odot,\quad r_*=R_*/R_\odot.
\]

In the supplied files, `freq_units=CYC_PER_DAY`; therefore an independent check is

\[
\omega_{n,\rm phys}=\frac{2\pi\,\mathrm{freq}_n}{86400\ {\rm s}}.
\]

The independent dataset scan (`05_data_values.json`) finds the supplied 0.15-solar-mass model has `G_inferred=6.674300000000002e-8` in CGS; its frequency conversion agrees to numerical precision. Its f-mode has `omega_hat=1.4477662970484946`, `omega_phys=0.004419416964833397 /s`, `freq=60.77134559843275 cycles/day`, and a period of 1421.722674546607 s.

The overlaps

\[
N_n=\frac{R_*^3}{M_*}\int_0^1\rho x^2(\xi_r^2+6\xi_h^2)dx,\qquad
D_n=\frac{R_*^3}{M_*}\int_0^1\rho x^3(\xi_r+3\xi_h)dx
\]

are dimensionless if `rho`, `R_star`, and `M_star` are consistently in CGS, SI, or the same code units. Reading raw CGS data and retaining `R_cm**3/M_g` is correct. The original `1000*(R/100)**3/(M/1000)` is algebraically exactly `R**3/M`. No extra conversion belongs in either overlap. A GYRE eigenfunction rescaling `xi -> a xi` changes `N -> a**2 N` and `D -> a D`; `D**2/N` is invariant. The radial coordinate `x` remains `r/R_star` regardless of the orbital unit system.

## Canonical amplitudes

For a tensor amplitude `q` in the source convention,

\[
L_n=\frac{4\pi}{15}M_*R_*^2N_n(\dot q_n:\dot q_n-\omega_n^2q_n:q_n)
-\frac12Q_n:E,
\qquad
Q_n=\frac{16\pi}{15}M_*R_*^2D_nq_n.
\]

If

\[
c_n=\sqrt{\frac{32\pi}{15}M_*R_*^2\frac{D_n^2}{N_n}}\ge0,
\]

then the matching canonical coordinate is

\[
u_n=\operatorname{sgn}(D_n)\sqrt{\frac{8\pi}{15}M_*R_*^2N_n}\,q_n,
\qquad Q_n=c_nu_n.
\]

It gives

\[
L_n=\frac12(\dot u_n:\dot u_n-\omega_n^2u_n:u_n)-\frac12c_nu_n:E,
\qquad \ddot u_n+\omega_n^2u_n=-\frac{c_n}{2}E.
\]

Alternatively, use `u=sqrt((8*pi/15)*M*R**2*N)*q` and the **signed** coefficient `c=sqrt((32*pi/15)*M*R**2)*D/sqrt(N)`. Either choice works; mixing them flips displacements of modes with negative overlap. The orbit and energy are insensitive to a consistent sign gauge. A mode with `D=0` is unforced, and its sign gauge can be chosen independently.

The tensor product includes both off-diagonal components, or an orthonormal STF basis must be used. The canonical dimensions are `[u]=[c]=mass^(1/2)*length` and `[udot]=mass^(1/2)*length/time`. The mode energy has no additional stellar mass factor after this normalization.

For the 0.15-solar-mass f-mode, `N=0.07957747154594766`, `D=0.06956951620721644`. In individual-star units: `u/q=0.3651483716701107`, `c=0.6384519404156934`. In solar units: `u/q=0.026180802111578163`, `c=0.04577641640115956`, `omega=7.039505725868956` (using the rounded radius specified in the task).

## Rescaling to one-star units

Let a chosen reference star have solar-unit mass `m` and radius `r`. Unit conversions from `G=M_reference=R_reference=1` to solar code units are

| Quantity | Multiply the one-star-unit value by |
|---|---|
| masses, including total mass and reduced mass | \(m\) |
| positions and separation | \(r\) |
| time | \(\sqrt{r^3/m}\) |
| velocities | \(\sqrt{m/r}\) |
| angular frequencies | \(\sqrt{m/r^3}\) |
| energies | \(m^2/r\) |
| angular momenta | \(m^{3/2}r^{1/2}\) |
| quadrupoles | \(mr^2\) |
| \(u,c\) | \(\sqrt m\,r\) |
| \(\dot u\) | \(m/\sqrt r\) |
| tidal tensors | \(m/r^3\) |
| tidal deformabilities | \(r^5\) |

For equal stars, one-star units give `M1=M2=1`, `Mtot=2`, and `mu=1/2`; solar units for this example give `M1=M2=.15`, `Mtot=.30`, `mu=.075`. The relative Kepler acceleration uses `Mtot`, whereas the field driving star A uses companion mass `M_B`. Tidal backreaction acceleration is its force divided by `mu`. Confusing these three masses introduces factors of two for equal stars. A companion without deformable modes retains its point mass in the orbit and in the driving field; only its own mode list and quadrupole vanish.

## Specified capture scales

For `M*=0.15 M_sun`, `R*=0.1851262271 R_sun`, `rp=3 R*`, `vinf=0.02 sqrt(G M*/R*)`:

| Quantity | Value |
|---|---|
| stellar radius | 128792.31619347002 km |
| stellar dynamical time | 327.59214813089636 s |
| stellar velocity unit | 393.148361242188 km/s |
| stellar energy unit | 4.610097483176214e40 J |
| stellar angular momentum unit | 1.510231737606535e43 kg m²/s |
| `t_star/t0` | 0.20566306121866001 |
| incoming relative speed | 7.862967224843761 km/s |
| incoming speed in solar code units | 0.01800286604731364 |
| specified point-mass pericenter | 0.5553786813 R_sun = 386376.94858041004 km |
| point-mass pericenter relative speed | 454.0367145765523 km/s |
| point-mass eccentricity | 1.0006 |
| incoming total orbital energy | 4.610097483176215e36 J |
| incoming energy in stellar units | 1.000000000000000e-4 |
| incoming energy in solar units | 1.215386947190693e-5 |
| specific relative angular momentum in stellar units | 3.4646211914147265 |
| impact parameter | 173.2310595707363 R_star = 32.069612474865764 R_sun |

These follow from

\[
E_\infty=\tfrac12\mu v_\infty^2,\quad
v_p^2=v_\infty^2+\frac{2G(M_1+M_2)}{r_p},\quad
e=1+\frac{r_pv_\infty^2}{G(M_1+M_2)},\quad
h=r_pv_p,\quad b=h/v_\infty.
\]

Thus net energy transfer exceeding `1e-4` in individual-star energy units makes the first outgoing orbit bound when the encounter starts from unexcited modes at infinity. The specified `rp` is the point-mass orbital parameter; a coupled integration must measure its actual pericenter. Finite-start separation requires including the initial interaction energy and initial mode energy in a capture energy balance.

Checked analytically from source definitions and numerically with Python's standard-library `math`; GYRE values were cross-checked against the independent full-data scan in audit 05. No source code was modified.
