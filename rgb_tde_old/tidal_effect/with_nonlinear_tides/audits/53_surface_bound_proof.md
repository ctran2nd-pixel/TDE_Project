# Audit 53: rigorous angular surface-displacement bound

Status: PASS. The revised eigenvalue-spread bound in `binary_tides.py` is mathematically valid. It is sharp for admissible symmetric trace-free matrices. No core changes were needed.

For a unit surface direction \(n\), write the dimensionless linear surface displacement as

\[
d(n)=(n^TAn)n+2[Bn-(n^TBn)n],
\]

where \(A\) and \(B\) are the radial and horizontal mode sums. The two terms are orthogonal, so

\[
\|d(n)\|^2=(n^TAn)^2+4[n^TB^2n-(n^TBn)^2].
\]

The radial term satisfies \(|n^TAn|\leq\|A\|_{\rm op}\). Diagonalize the real symmetric matrix \(B\), write its eigenvalues as \(b_i\), and use weights \(w_i=n_i^2\), with \(w_i\geq0\) and \(\sum_iw_i=1\). The expression in square brackets is the variance of these eigenvalues under the weights \(w_i\). Let \(m=\min_i b_i\), \(M=\max_i b_i\), and \(\bar b=\sum_iw_ib_i\). Since \((b_i-m)(M-b_i)\geq0\),

\[
\sum_iw_ib_i^2-\bar b^2
\leq(M-\bar b)(\bar b-m)
\leq\frac{(M-m)^2}{4}.
\]

Consequently,

\[
\boxed{\max_{\|n\|=1}\|d(n)\|
\leq\sqrt{\|A\|_{\rm op}^2+[\lambda_{\max}(B)-\lambda_{\min}(B)]^2}.}
\]

Trace freedom is not required for the inequality, though it holds for the physical mode sums. This result improves or equals the earlier bound using \(4\|B\|_{\rm op}^2\), because the spectral spread cannot exceed \(2\|B\|_{\rm op}\).

The inequality can saturate. Choose \(B=\operatorname{diag}(-2,0,2)\), \(n=(1,0,1)/\sqrt2\), and \(A=3nn^T/2-I/2\). Both matrices are STF. The radial term reaches \(\|A\|_{\rm op}=1\) at this direction, while the horizontal variance reaches its maximum. Both the exact displacement and the bound equal \(\sqrt{17}\).

The independent executable `53_surface_bound_proof.py` constructs artificial surface modes that encode arbitrary STF matrices, then checks the actual `BinaryTideCalculator.diagnostics` output. It includes zero, purely radial, purely horizontal, commuting, saturating noncommuting, and 128 random cases spanning seven amplitude decades. It also checks orthogonal rotations and the surface-enclosure formula. Results:

- 133 matrix pairs and 65,536 dense random directions per pair, totaling 8,716,288 directional evaluations
- Maximum relative difference between the code bound and independent eigenvalue calculation: \(6.81\times10^{-16}\)
- Maximum relative bound change under rotation: \(1.15\times10^{-15}\)
- Largest dense directional maximum divided by the bound: 0.9999981
- Saturating example: 4.123105625617660 versus bound 4.123105625617661
- No violations beyond floating-point roundoff

The 14-direction diagnostic is a lower estimate of the true directional maximum. Its directions are fixed in the Cartesian frame, so this sampled maximum need not be rotation invariant. The spectral bound is an upper bound over all surface directions and is rotation invariant.

For each evaluated state, every point on the linearized stellar surface obeys \(\|R_*[n+d(n)]\|\leq R_*(1+d_{\rm upper})\). A positive `surface_enclosure_gap` therefore proves that the two enclosed linearized surfaces do not intersect at that state. It is a sufficient condition, not a necessary condition.

The angular bound is rigorous at every time where it is evaluated. However, minima or maxima over saved time samples do not by themselves bound every intermediate integration time. The current termination event tests spherical background contact, not contact between deformed surfaces. Reports should say “positive enclosure gap at all saved times” unless an additional continuous-time bound or event calculation is supplied. This geometric check also does not establish small interior strain or validity of linear stellar dynamics.

Reproduce with `python audits/53_surface_bound_proof.py` from the parent work directory, or execute the script by its absolute path. Machine-readable results are in `53_surface_bound_proof.json`.
