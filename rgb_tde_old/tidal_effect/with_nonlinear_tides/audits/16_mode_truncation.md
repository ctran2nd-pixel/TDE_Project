# Audit 16 — supplied-mode truncation in the capture encounter

The f mode accounts for nearly all of the energy retained by the stars after this encounter. Adding all ten supplied p modes preserves capture and changes the final orbital energy by 5.808788e-05 relative to the all-mode result.

Two equal `MAMS0p15Msun` stars were evolved from incoming separation $R_0=60R_\star$, with point-mass osculating pericenter $r_p=3R_\star$ and asymptotic speed $v_\infty=0.02\sqrt{GM_\star/R_\star}$. Both stars initially have zero mode amplitude and momentum. The measured stellar radius is $R_\star=0.18512622710448365R_\odot$. The same equations, initial orbit, finite starting separation, stopping event and numerical tolerances were used in both runs.

The all-mode calculation contains $n_{pg}=0,1,\ldots,10$ per star. The f-mode calculation contains only $n_{pg}=0$. This stellar file has no supplied g modes. Both integrations stop at the outbound crossing of $R=60R_\star$. Pericenter is measured from a separate root of $\boldsymbol R\cdot\boldsymbol V=0$, which avoids time-sampling bias.

All energies below use $GM_\odot^2/R_\odot$. Mode energies sum both stars.

| Quantity | All 11 modes per star | f mode per star |
|---|---|---|
| Initial orbital energy | 1.21538694716128e-05 | 1.21538694716128e-05 |
| Final orbital energy | -6.47641838178426e-05 | -6.47604218035574e-05 |
| Final total mode energy | 7.69089761516771e-05 | 7.69052141254137e-05 |
| Final interaction energy | 9.07713778326946e-09 | 9.07714993841662e-09 |
| Measured pericenter / $R_\star$ | 2.99600217385702 | 2.99601312379118 |
| Duration / s | 109296.40355 | 109296.350569 |
| Static $k_2$ from retained modes | 0.146275237259517 | 0.145854811781956 |

Including the p modes changes the final mode energy by 4.8915308e-05 relative to the all-mode result. The measured pericenter changes by -3.6548485e-06. Both final orbital energies are negative while the initial orbital energy is positive.

In the all-mode run, the final energies are

$$
E_f=7.69089118411e-05,\qquad
E_{p,\mathrm{total}}=6.43105456402e-11,\qquad
\frac{E_{p,\mathrm{total}}}{E_{\mathrm{modes}}}=8.3619038e-07.
$$

The first p mode contributes $6.43104056068e-11$, summed over both stars. All higher supplied p modes together contribute less than $1.5\times10^{-16}$ at the outbound endpoint. Such extremely small energies should be interpreted at the absolute integration tolerance used here. The p-mode contribution to the static $k_2$ is 0.287421 percent. Its change to the orbit and to f-mode excitation explains why the change in final total mode energy exceeds the direct residual energy in the p modes.

The integrator was DOP853 with relative tolerance $10^{-11}$, absolute tolerance $2\times10^{-14}$ and common maximum step $0.00603640158554$ in $\sqrt{R_\odot^3/(GM_\odot)}$ units. The final-minus-initial total-energy errors were $5.00088e-18$ and $1.81888e-16$. The corresponding relative total-angular-momentum errors were $1.42621e-14$ and $2.09925e-14$. These are endpoint checks, not maxima over the entire trajectory.

The numerical comparison establishes insensitivity of this single capture encounter to the supplied p modes at the stated precision. It does not test omitted radial orders, additional angular multipoles, nonlinear tides or later pericenter passages. Negative orbital energy on the first outbound leg establishes initial tidal binding within this conservative model. Long-term survival is a separate dynamical question.

Raw numerical output is in `16_mode_truncation_data.json`.
