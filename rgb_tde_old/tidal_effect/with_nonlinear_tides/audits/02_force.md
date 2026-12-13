# Audit 02 — Newtonian force and quadrupole order

The monopole–quadrupole force, its sign, its coefficient (5/2), its radial coefficient (9/2), and its reduced-mass factor in the proposed formalism are correct. This verdict assumes the standard STF mass quadrupole

\[
Q_{A,ij}=\int d^3x\,\rho_A(\boldsymbol x)
\left(x_ix_j-\frac13\delta_{ij}r^2\right),
\qquad
\boldsymbol R=\boldsymbol z_1-\boldsymbol z_2.
\]

The source inspected was `inspection/PerTDE-main/TDECalculator.py`. Its tidal tensor has the sign convention

\[
E_{A,ij}=\partial_i\partial_j\left(-\frac{GM_B}{R}\right)
=\frac{GM_B}{R^3}(\delta_{ij}-3n_in_j),
\qquad B\ne A.
\]

The change of sign of the companion displacement when exchanging the two stars does not change this rank-two field.

The interaction energy follows directly from the pairwise Newtonian energy. Center each internal coordinate system on the corresponding mass center, so both dipoles vanish. Expanding gives

\[
\begin{aligned}
U_{12}
&=-G\int d^3x\,d^3y\,
\frac{\rho_1(\boldsymbol x)\rho_2(\boldsymbol y)}{|\boldsymbol R+\boldsymbol x-\boldsymbol y|}\\
&=-\frac{GM_1M_2}{R}
-\frac G2(M_2Q_{1,ij}+M_1Q_{2,ij})\partial_i\partial_j\frac1R
+\cdots\\
&=-\frac{GM_1M_2}{R}
+\frac12Q_{1,ij}E_{1,ij}
+\frac12Q_{2,ij}E_{2,ij}+\cdots.
\end{aligned}
\]

The factor (1/2) in each quadrupolar term comes from the Taylor expansion. The pair energy is counted once. The two quadrupolar terms describe the two separate contributions (Q_1M_2) and (M_1Q_2), so retaining both introduces no double counting.

Writing the center-of-mass kinetic energy and the relative kinetic energy separately gives

\[
T=\frac{M_1+M_2}{2}\dot{\boldsymbol Z}^{,2}
+\frac\mu2\dot{\boldsymbol R}^{,2},
\qquad
\mu=\frac{M_1M_2}{M_1+M_2}.
\]

The pair potential depends only on \(\boldsymbol R\). Thus

\[
\ddot{\boldsymbol Z}=0,
\qquad
\mu\ddot R_i=-\partial_{R_i}U_{12},
\qquad
\boldsymbol F_1=-\boldsymbol F_2.
\]

The orbital derivative holds the mode coordinates and hence both quadrupoles fixed. This gives

\[
\partial_iE_{A,jk}
=\frac{3GM_B}{R^4}
\left(5n_in_jn_k-\delta_{jk}n_i-\delta_{ij}n_k-\delta_{ik}n_j\right).
\]

Using the STF property,

\[
-\frac12Q_{A,jk}\partial_iE_{A,jk}
=\frac{3GM_B}{R^4}
\left[Q_{A,ij}n_j-\frac52 Q_{A,jk}n_jn_k\,n_i\right].
\]

The relative equation is therefore

\[
\boxed{
\mu\ddot R_i
=-\frac{GM_1M_2}{R^2}n_i
+\frac{3G}{R^4}\sum_A M_B
\left[Q_{A,ij}n_j-\frac52Q_{A,nn}n_i\right].
}
\]

The point-mass acceleration obtained after dividing by \(\mu\) is \(-G(M_1+M_2)\boldsymbol n/R^2\), as required. In the orbital plane, the two projections are

\[
\begin{aligned}
F_{{\rm tidal},R}&=-\frac{9G}{2R^4}\sum_A M_BQ_{A,nn},\\
F_{{\rm tidal},\phi}&=\frac{3G}{R^4}\sum_A M_BQ_{A,n\phi},\\
\frac{dJ_{{\rm orb},z}}{dt}&=\frac{3G}{R^3}\sum_A M_BQ_{A,n\phi}.
\end{aligned}
\]

For an equilibrium quadrupole \(Q_A=-\lambda_A E_A\), a positive \(\lambda_A\) gives \(Q_{A,nn}=2\lambda_A GM_B/R^3>0\). The additional radial force is attractive. Combining the elastic energy with the interaction energy before eliminating \(Q_A\) gives

\[
U_{\rm tidal}^{\rm ad}
=-\frac14\sum_A\lambda_A E_A:E_A
=-\frac{3G^2}{2R^6}\sum_A\lambda_AM_B^2,
\]

and hence

\[
-\partial_RU_{\rm tidal}^{\rm ad}
=-\frac{9G^2}{R^7}\sum_A\lambda_AM_B^2.
\]

This is exactly the preceding fixed-quadrupole force after substituting the equilibrium response. Substituting \(Q=-\lambda E\) into the interaction energy alone and differentiating would double this force, because it omits the elastic energy.

The first quadrupole–quadrupole term in the pair expansion has the coefficient

\[
\boxed{
U_{QQ}=-\frac G4 Q_{1,ij}Q_{2,kl}
\partial_i\partial_j\partial_k\partial_l\frac1R.
}
\]

The coefficient \(1/4=1/(2!2!)\) follows by choosing two internal coordinates from each star in the fourth-order Taylor term. For STF quadrupoles this becomes

\[
\boxed{
U_{QQ}=-\frac{G}{4R^5}
\left[105Q_{1,nn}Q_{2,nn}
-60(Q_1\boldsymbol n)\cdot(Q_2\boldsymbol n)
+6Q_1:Q_2\right].
}
\]

With induced response \(Q_A\sim\lambda_A GM_B/R^3\), this term scales as

\[
U_{QQ}\sim \frac{G^3\lambda_1\lambda_2M_1M_2}{R^{11}}.
\]

The retained induced-tide energy is linear in each polarizability and scales as \(G^2\lambda_AM_B^2/R^6\). Omitting \(U_{QQ}\) is consequently consistent with leading induced quadrupolar tides. Its field correction relative to the companion monopole is controlled by \(\lVert Q_B\rVert/(M_BR^2)\). This parameter should remain small in the simulations.

The omission also requires a clear specification of the truncation. The quadratic stellar oscillator energy is retained, while direct gravitational coupling between the two quadrupoles is omitted at subleading finite-size order. A model described as retaining every quadratic term in the mode amplitudes would require \(U_{QQ}\), since it is bilinear in the two stars' amplitudes. Adding it consistently changes both the orbital force and the mode driving. The associated additional driving field is

\[
E^{(Q_B)}_{A,ij}
=-\frac G2Q_{B,kl}\partial_i\partial_j\partial_k\partial_l\frac1R.
\]

When expressing the total potential through the two stars' full tidal fields, the cross term is included once as \(U_{QQ}\). The expression \(\tfrac12\sum_A Q_A:(E_A^{(M_B)}+E_A^{(Q_B)})\) would include \(U_{QQ}\) twice. The unambiguous total is \(U_{MM}+U_{MQ}+U_{QQ}\) with the coefficients derived above.

An independent numerical check evaluated 100 random pairs of real STF quadrupoles. Centered finite differences of the monopole–quadrupole potential agreed with the force formula with maximum relative residual \(8.25\times10^{-10}\). Independently contracting the full fourth-derivative tensor agreed with the compact \(U_{QQ}\) contraction with maximum normalized residual \(1.40\times10^{-14}\). These are algebraic implementation checks, not orbit-integrator convergence tests.
