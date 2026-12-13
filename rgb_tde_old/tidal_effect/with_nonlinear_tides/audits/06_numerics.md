# Audit 06 — canonical modes and numerical integration

The proposed mass normalization is correct. A real orthonormal STF basis gives five canonical oscillator coordinates per radial mode, or three coordinates for planar motion with reflection symmetric initial data. DOP853 is suitable for the initial binary and encounter demonstrations. An explicit conservative split is available when long integrations or many high frequency modes make adaptive integration expensive.

This audit derives the normalization and an exact oscillator substep, checks them with independently written numerical functions, and specifies acceptance criteria for a weak capture. It does not constitute a stellar encounter convergence result.

## Canonical normalization

Suppress the star and radial mode labels for this calculation. The existing formalism gives

\[
L_{\rm mode}=\frac{4\pi}{15}MR_*^2N
(\dot q_{ij}\dot q_{ij}-\omega^2q_{ij}q_{ij}),
\qquad
Q_{ij}=\frac{16\pi}{15}MR_*^2Dq_{ij}.
\]

Define

\[
K=\frac{8\pi}{15}MR_*^2N,
\qquad u_{ij}=\sqrt K q_{ij},
\qquad v_{ij}=\dot u_{ij},
\qquad c=\frac{16\pi MR_*^2D}{15\sqrt K}.
\]

Then

\[
c^2=\frac{32\pi}{15}MR_*^2\frac{D^2}{N},
\qquad Q_{ij}=cu_{ij},
\qquad
H_{\rm mode}+H_{\rm int}
=\frac12(v_{ij}v_{ij}+\omega^2u_{ij}u_{ij})+\frac c2u_{ij}E_{ij},
\]

and the equation of motion is

\[
\ddot u_{ij}+\omega^2u_{ij}=-\frac c2E_{ij}.
\]

The coefficient (c) carries the sign of (D) with the stated definition of (u). Taking the positive square root for (c) is equivalent if (u=\operatorname{sgn}(D)\sqrt K q), or if the stored eigenfunctions are flipped consistently so that (D\geq0). Position reconstruction must retain this choice. Orbit and quadrupole evolution depend only on (D^2/N) for initially unexcited modes, so this sign issue can remain hidden until a displacement plot is produced.

## STF basis and angular momentum

One convenient ordering is

\[
B_0=\frac{\operatorname{diag}(1,-1,0)}{\sqrt2},
\quad B_1=\frac{e_xe_y^T+e_ye_x^T}{\sqrt2},
\quad B_2=\frac{e_xe_z^T+e_ze_x^T}{\sqrt2},
\quad B_3=\frac{e_ye_z^T+e_ze_y^T}{\sqrt2},
\quad B_4=\frac{\operatorname{diag}(-1,-1,2)}{\sqrt6}.
\]

It satisfies

\[
B_{\alpha,ij}B_{\beta,ij}=\delta_{\alpha\beta},
\qquad
\sum_\alpha B_{\alpha,ij}B_{\alpha,kl}
=\frac12(\delta_{ik}\delta_{jl}+\delta_{il}\delta_{jk})-\frac13\delta_{ij}\delta_{kl}.
\]

With (u_{ij}=\sum_\alpha u_\alpha B_{\alpha,ij}) and (E_\alpha=B_{\alpha,ij}E_{ij}), ordinary Euclidean coordinate sums give the correct tensor contractions. Using raw entries (u_{xx},u_{yy},u_{xy},u_{xz},u_{yz}) with a Euclidean norm would give incorrect off diagonal weights and would also miss the dependent (u_{zz}) contribution.

The conserved total angular momentum is

\[
J_k=(\boldsymbol R\times\boldsymbol P)_k
+2\sum_{A,n}\epsilon_{kij}u_{An,i\ell}v_{An,j\ell},
\qquad \boldsymbol P=\mu\dot{\boldsymbol R}.
\]

In the planar subspace ((B_0,B_1,B_4)), this becomes

\[
J_z=R_xP_y-R_yP_x+2\sum_{A,n}(u_{An,0}v_{An,1}-u_{An,1}v_{An,0}).
\]

Both the factor two and the order of the factors are necessary. The planar restriction is consistent when the initial (xz,yz) modes vanish and the orbit starts in the (xy) plane.

## Adaptive integration

Integrate the first order system for ((\boldsymbol R,\boldsymbol P,u,v)), evaluating the quadrupole and orbital force from the same state at every right hand side call. A historical convolution on a separately updated orbital path would not implement these canonical equations.

The official SciPy documentation specifies DOP853 as an explicit method of order eight. It controls component errors using `atol + rtol * abs(y)`, supports a component dependent `atol`, and permits a finite `max_step`. These facts support DOP853 as a convenient first implementation with dense output and event detection. The mathematical method does not conserve the Hamiltonian or angular momentum exactly.

Reference checked on 2026-10-11

<https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.DOP853.html>

Use dimensionless variables throughout. A useful stellar scale is (L_0=R_\odot), (M_0=M_\odot), (t_0=\sqrt{L_0^3/(GM_0)}). Then (u_0=\sqrt{M_0}L_0), (v_0=u_0/t_0), and (c_0=\sqrt{M_0}L_0). The same scalar absolute tolerance for positions, momenta and arbitrarily small mode amplitudes has no invariant accuracy meaning.

For comparable modal energy accuracy, one can assign tolerances to (\omega u) and (v) in the same energy units. With an energy scale (E_0), modal variables (\omega u/\sqrt{E_0}) and (v/\sqrt{E_0}) contribute symmetrically to the quadratic mode energy. Keeping ((u,v)) as state variables is equally valid if the absolute tolerances reflect these weights. Positive nonzero frequencies are assumed for this rescaling.

A practical initial comparison is `rtol=1e-10` against `rtol=1e-12`, with absolute tolerances sufficiently below the smallest dynamically relevant mode amplitude. These are starting settings. The capture margin and convergence determine acceptance. High frequency p modes can dominate the step count even when their coupling is weak. Retained mode choices should be recorded and checked against both the static deformability sum and encounter deposited energy.

## An exact forced oscillator split

Write

\[
H=T+B,
\qquad T=\frac{P^2}{2\mu},
\]

\[
B=-\frac{GM_1M_2}{R}
+\sum_{A,n,\alpha}\left[
\frac12(v_{An,\alpha}^2+\omega_{An}^2u_{An,\alpha}^2)
+\frac{c_{An}}2u_{An,\alpha}E_{A,\alpha}(\boldsymbol R)
\right].
\]

The exact (T) flow drifts (\boldsymbol R\) by (h\boldsymbol P/\mu\). During the (B) flow, (\boldsymbol R) stays fixed. For each oscillator let (f_\alpha=-cE_\alpha(\boldsymbol R)/2). The exact updates are

\[
u'_\alpha=\cos(\omega h)u_\alpha
+\frac{\sin(\omega h)}\omega v_\alpha
+\frac{1-\cos(\omega h)}{\omega^2}f_\alpha,
\]

\[
v'_\alpha=-\omega\sin(\omega h)u_\alpha
+\cos(\omega h)v_\alpha
+\frac{\sin(\omega h)}\omega f_\alpha.
\]

The orbital momentum must respond to the changing oscillator throughout this substep. Its exact update is

\[
P'_i=P_i-h\frac{GM_1M_2}{R^3}R_i
-\frac12\sum_{A,n,\alpha}c_{An}
\frac{\partial E_{A,\alpha}}{\partial R_i}
\int_0^h u_{An,\alpha}(s)\,ds,
\]

where

\[
\int_0^h u_\alpha(s)\,ds
=\frac{\sin(\omega h)}\omega u_\alpha
+\frac{1-\cos(\omega h)}{\omega^2}v_\alpha
+\left[\frac h{\omega^2}-\frac{\sin(\omega h)}{\omega^3}\right]f_\alpha.
\]

The symmetric composition (T(h/2)B(h)T(h/2)) is a second order symplectic integrator for a fixed timestep. Every exact subflow is rotationally invariant, so total angular momentum is conserved up to floating point error. Freezing (u) in the orbital momentum kick would lose this property.

Use stable expressions for small (z=\omega h)

\[
\frac{\sin(\omega h)}\omega=h\,\operatorname{sinc}(z),
\qquad
\frac{1-\cos(\omega h)}{\omega^2}
=\frac{h^2}{2}\operatorname{sinc}^2(z/2),
\]

\[
\frac h{\omega^2}-\frac{\sin(\omega h)}{\omega^3}
=h^3\left(\frac16-\frac{z^2}{120}+\frac{z^4}{5040}+O(z^6)\right).
\]

Here (\operatorname{sinc}(z)=\sin z/z). NumPy's normalized function requires `np.sinc(z / np.pi)`. Exact oscillator substeps remove the free oscillator stability restriction. Accuracy of the changing tidal field still requires timestep convergence, including checks for resonance or aliasing when the retained frequencies are poorly sampled. Arbitrarily adapting a symplectic step by the current state also changes its symplectic status.

## Numerical checks actually performed

An independent temporary Python calculation used two oscillators, all five STF components, (G=1), (M_1=1), (M_2=0.8), (c=(0.15,-0.10)), and (\omega=(1.7,3.1)). It implemented the projected tidal gradient directly from the tensor expression. The purpose was to check coefficients and integration algebra without relying on the new shared source.

| Check | Result |
|---|---:|
| Maximum STF Gram matrix error | (2.22\times10^{-16}) |
| Centered finite difference (dH/dt) on a random state | (1.39\times10^{-12}) |
| Maximum centered finite difference component (dJ/dt) | (1.30\times10^{-13}) |
| Maximum one step (B) energy error, (h=0.01,0.7,12) | Zero at displayed double precision |
| Maximum one step total angular momentum error | (2.78\times10^{-17}) |

For a circular Kepler initial orbit at (R=6) with unexcited modes, the split was integrated to (t=50) and compared with DOP853 at `rtol=1e-12, atol=1e-14`.

| Step (h) | Final state Euclidean error | Maximum absolute Hamiltonian error | Maximum angular momentum error |
|---|---:|---:|---:|
| 0.20 | (3.5510\times10^{-3}) | (4.85\times10^{-10}) | (1.55\times10^{-15}) |
| 0.10 | (8.8790\times10^{-4}) | (4.42\times10^{-11}) | (7.11\times10^{-15}) |
| 0.05 | (2.2199\times10^{-4}) | (1.39\times10^{-11}) | (4.66\times10^{-15}) |

The final state error decreases by approximately four for each halving, as required for a second order method. The small energy errors in this nearly circular case coexist with appreciably larger phase errors. Energy conservation alone therefore cannot establish orbit accuracy.

## Weak capture acceptance criteria

Use the absolute error in total energy and compare it directly with the final negative orbital energy. The denominator (|H(t_0)|) is inappropriate for a nearly parabolic initial encounter because it can vanish. A positive reference such as (GM_1M_2/R_p) is suitable for a displayed dimensionless error, but the capture claim must additionally resolve its much smaller binding margin.

At an outgoing point where coupling is weak, require

\[
E_{\rm orb,out}<0,
\qquad
\max_t|H(t)-H(t_0)|\ll |E_{\rm orb,out}|,
\qquad
|E_{\rm int,out}|\ll |E_{\rm orb,out}|.
\]

The numerical variation in (E_{\rm orb,out}) under tighter tolerances, finer output or event location, and a larger initial separation must also be small compared with this margin. A one percent margin criterion is an illustrative minimum. A decisive demonstration should make the numerical uncertainty much smaller.

An additional work diagnostic can avoid relying exclusively on a cancellation between kinetic and potential energy

\[
W(t)=\int_{t_0}^t\boldsymbol F_{\rm tidal}\cdot\dot{\boldsymbol R}\,dt',
\qquad
E_{\rm orb}(t)-E_{\rm orb}(t_0)=W(t).
\]

The integrand uses the same physical tidal force. An auxiliary ODE for (W), or independently converged quadrature, should agree with the directly evaluated orbital energy. This diagnostic is complementary to the total energy test.

For a bound outgoing trajectory, its apocenter may be smaller than the chosen initial separation. An event that requires returning to that separation can fail legitimately. Evaluate the first outgoing interval at sufficiently weak coupling, or follow to apocenter while retaining the full energy decomposition. A negative orbital energy after the first passage establishes first passage capture in this conservative model. Later pericenter passages can return mode energy to the orbit, so permanent capture requires subsequent evolution or a specified dissipative mechanism.
