r"""Tests for the equations of motion: forces, the right-hand side, the static limit.

Three kinds of check. First, the old code's forces at its 20 random states per
star pair (``goldens/binary/unit__*.npz``): the new right-hand side must give
the same numbers to rounding, through both the fast closure the integrator
uses and the vectorised public functions. Second, identities that hold for a
reason statable in one sentence -- :math:`\dot H=0` with the gradient computed
independently here, rotation covariance, time reversal, invariance under
GYRE's eigenfunction normalisation, the Newtonian homology, the exchange of
the two bodies. Third, the static limit: the force at fixed modes, and the
factor-of-two trap of differentiating only the interaction energy.

Golden arrays put the sample index first; the package puts it last, hence the
transposes.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from bintides.bodies import Binary, TidalBody, available_stars, load_star  # noqa: E402
from bintides.stf import tidal_tensor, to_components, to_tensor  # noqa: E402
from bintides.system import (  # noqa: E402
    acceleration,
    mode_force,
    point_mass_acceleration,
    rhs,
    static_potential,
    static_radial_force,
    static_response,
    tidal_acceleration,
)
from conftest import LEGACY_STAR_DIR, HAVE_LEGACY_STARS, needs_legacy_stars  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GOLDEN = os.path.join(ROOT, "goldens", "binary")
HAVE_STARS = bool(available_stars())
needs_stars = pytest.mark.skipif(not HAVE_STARS, reason="GYRE star files absent")

#: The four star pairs of the unit goldens: (model, kind) per body.
PAIRS = {
    "equal_0p15": (("MAMS0p15Msun", "all"), ("MAMS0p15Msun", "all")),
    "unequal_0p15_0p3": (("MAMS0p15Msun", "all"), ("MAMS0p3Msun", "all")),
    "f1Msun_g0p5": (("MAMS1Msun", "f"), ("MAMS0p5Msun", "g")),
    "0p15_pointmass": (("MAMS0p15Msun", "all"), ("MAMS0p15Msun", "none")),
}


def blockwise_error(binary: Binary, a: np.ndarray, b: np.ndarray) -> float:
    """Largest of the R, V, u, p block errors, each relative to that block's size in ``b``."""
    worst = 0.0
    for sl in (binary.layout.R_slice, binary.layout.V_slice,
               binary.layout.u_slice, binary.layout.p_slice):
        scale = np.max(np.abs(b[sl])) if b[sl].size else 0.0
        if scale > 0:
            worst = max(worst, float(np.max(np.abs(a[sl] - b[sl])) / scale))
    return worst


def random_states(binary: Binary, seed: int, count: int = 6) -> np.ndarray:
    """Generic states, shape ``(size, count)``: 3-D orbit, all five components excited.

    Mode amplitudes are the static response plus a free part of the same size,
    so every term of the equations is of its physical order (equal amplitudes in
    all modes would let p modes dominate unphysically).
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        r = binary.contact_radius * rng.uniform(1.5, 6.0)
        n = rng.normal(size=3)
        R = r * n / np.linalg.norm(n)
        V = rng.normal(size=3) * np.sqrt(binary.total_mass / r)
        u_ad = static_response(binary, R)
        scale = np.max(np.abs(u_ad), axis=1, keepdims=True)
        u = u_ad + scale * rng.normal(size=u_ad.shape)
        p = binary.omega[:, None] * scale * rng.normal(size=u_ad.shape)
        out.append(binary.layout.pack(R, V, u, p))
    return np.stack(out, axis=1)


@pytest.fixture(scope="module")
def binaries():
    if not HAVE_STARS:
        pytest.skip("GYRE star files absent")
    cache = {}
    out = {}
    for pid, specs in PAIRS.items():
        bodies = []
        for name, kind in specs:
            if name not in cache:
                cache[name] = load_star(name)
            bodies.append(TidalBody.from_star(cache[name], kind=kind))
        out[pid] = Binary(*bodies)
    return out


@pytest.fixture(scope="module")
def unequal(binaries):
    """Current 0.15 + 0.3 Msun pair, with 21 + 41 l=2 modes."""
    return binaries["unequal_0p15_0p3"]


@pytest.fixture(scope="module")
def legacy_binaries():
    """Bodies for exact comparisons to frozen PerTDE golden arrays only."""
    if not HAVE_LEGACY_STARS:
        pytest.skip("legacy PerTDE GYRE star files absent")
    cache, out = {}, {}
    for pid, specs in PAIRS.items():
        bodies = []
        for name, kind in specs:
            if name not in cache:
                cache[name] = load_star(name, star_dir=LEGACY_STAR_DIR)
            bodies.append(TidalBody.from_star(cache[name], kind=kind))
        out[pid] = Binary(*bodies)
    return out


@pytest.fixture(scope="module")
def legacy_unequal(legacy_binaries):
    return legacy_binaries["unequal_0p15_0p3"]


# ----------------------------------------------------------------------
# against the old code
# ----------------------------------------------------------------------
@needs_legacy_stars
@pytest.mark.parametrize("pid", list(PAIRS))
def test_acceleration_matches_old_code(legacy_binaries, pid):
    """The relative acceleration at 20 random states, to rounding (per state)."""
    binary = legacy_binaries[pid]
    with np.load(os.path.join(GOLDEN, f"unit__{pid}.npz")) as g:
        R, u, want = g["R"].T, g["u"].transpose(1, 2, 0), g["acceleration"].T
    got = acceleration(binary, R, u)
    assert got.shape == want.shape == (3, 20)
    err = np.linalg.norm(got - want, axis=0) / np.linalg.norm(want, axis=0)
    assert err.max() < 2e-15


@needs_legacy_stars
@pytest.mark.parametrize("pid", list(PAIRS))
def test_rhs_matches_old_code(legacy_binaries, pid):
    """Fast closure (one state at a time) and vectorised path both reproduce the old rhs."""
    binary = legacy_binaries[pid]
    with np.load(os.path.join(GOLDEN, f"unit__{pid}.npz")) as g:
        y, want = g["y"].T, g["rhs"].T
    f = rhs(binary)
    fast = np.stack([f(0.0, y[:, i]) for i in range(y.shape[1])], axis=1)
    many = f(0.0, y)
    assert fast.shape == many.shape == want.shape
    for got in (fast, many):
        assert blockwise_error(binary, got, want) < 1e-15
    # The orbital block per state: the tidal part is ~1e-4 of the whole, so
    # this is the strongest test of the backreaction against the old code.
    acc = slice(3, 6)
    err = np.linalg.norm(fast[acc] - want[acc], axis=0) / np.linalg.norm(want[acc], axis=0)
    assert err.max() < 2e-15


@needs_legacy_stars
@pytest.mark.parametrize("pid", list(PAIRS))
def test_mode_force_matches_old_code(legacy_binaries, pid):
    binary = legacy_binaries[pid]
    with np.load(os.path.join(GOLDEN, f"unit__{pid}.npz")) as g:
        R, u, want = g["R"].T, g["u"].transpose(1, 2, 0), g["rhs"].T
    got = mode_force(binary, R, u)
    want = want[binary.layout.p_slice].reshape(binary.n_modes, 5, -1)
    assert np.max(np.abs(got - want)) <= 1e-15 * np.max(np.abs(want))


@needs_legacy_stars
def test_tidal_part_matches_old_code(legacy_unequal):
    """The tidal acceleration alone (old total minus Kepler): a total-only check would hide it."""
    with np.load(os.path.join(GOLDEN, "unit__unequal_0p15_0p3.npz")) as g:
        R, u, total = g["R"].T, g["u"].transpose(1, 2, 0), g["acceleration"].T
    old_tide = total - point_mass_acceleration(legacy_unequal, R)
    new_tide = tidal_acceleration(legacy_unequal, R, u)
    scale = np.linalg.norm(total, axis=0)
    # Bounded by the rounding of the old total, not of the (small) tide itself.
    assert np.max(np.linalg.norm(new_tide - old_tide, axis=0) / scale) < 1e-15
    assert np.min(np.linalg.norm(new_tide, axis=0) / scale) > 1e-9


# ----------------------------------------------------------------------
# the two code paths, and the shapes
# ----------------------------------------------------------------------
@needs_stars
@pytest.mark.parametrize("pid", list(PAIRS))
def test_fast_rhs_equals_public_functions(binaries, pid):
    binary = binaries[pid]
    y = random_states(binary, seed=7)
    f = rhs(binary)
    R, V, u, p = binary.layout.unpack(y)
    for i in range(y.shape[1]):
        fast = f(0.0, y[:, i])
        assert fast.shape == (binary.layout.size,)
        R_, V_, u_, p_ = binary.layout.unpack(fast)
        assert np.array_equal(R_, V[:, i]) and np.array_equal(u_, p[..., i])
        a = acceleration(binary, R[:, i], u[..., i])
        assert np.linalg.norm(V_ - a) <= 1e-15 * np.linalg.norm(a)
        force = mode_force(binary, R[:, i], u[..., i])
        assert np.max(np.abs(p_ - force)) <= 1e-15 * np.max(np.abs(force))


@needs_stars
def test_single_time_and_trailing_axis_agree(unequal):
    """Every public function takes one state or a time series (time last)."""
    y = random_states(unequal, seed=8, count=4)
    R, _, u, _ = unequal.layout.unpack(y)
    for fn in (tidal_acceleration, acceleration, mode_force):
        many = fn(unequal, R, u)
        one = np.stack([fn(unequal, R[:, i], u[..., i]) for i in range(4)], axis=-1)
        assert many.shape == one.shape
        assert np.max(np.abs(many - one)) <= 1e-15 * np.max(np.abs(one))
    assert static_response(unequal, R).shape == (unequal.n_modes, 5, 4)
    assert point_mass_acceleration(unequal, R[:, 0]).shape == (3,)


@needs_stars
def test_public_functions_validate_shapes(unequal):
    R = np.array([1.0, 0.5, 0.2])
    u = np.zeros((unequal.n_modes, 5))
    with pytest.raises(ValueError, match="shape"):
        acceleration(unequal, R[:2], u)
    with pytest.raises(ValueError, match="u has shape"):
        tidal_acceleration(unequal, R, u[:-1])
    with pytest.raises(ValueError, match="u has shape"):
        mode_force(unequal, np.stack([R, R], axis=1), u)
    with pytest.raises(ValueError, match="positive"):
        point_mass_acceleration(unequal, np.zeros(3))
    with pytest.raises(ValueError, match="u has shape"):
        tidal_acceleration(Binary(unequal.body1, unequal.body2, backreaction=False), R, u[:-1])
    for bad in (0.0, -1.0, np.nan, [1.0, np.inf]):
        with pytest.raises(ValueError, match="finite and positive"):
            static_potential(unequal, bad)
        with pytest.raises(ValueError, match="finite and positive"):
            static_radial_force(unequal, bad)


# ----------------------------------------------------------------------
# energy: dH/dt = 0 along the right-hand side
# ----------------------------------------------------------------------
def interaction_gradient(binary: Binary, R: np.ndarray, u: np.ndarray):
    r"""``(dE_int/dR, dE_int/du)`` of :math:`E_{\rm int}=\tfrac12\sum_AQ_A:\mathcal E_A`.

    Built from Cartesian tensors.

    Independent of system.py: :math:`\partial/\partial\boldsymbol R` uses the
    third derivative of :math:`-1/r`,
    :math:`\partial_k\mathcal T_{ij}=[15n_in_jn_k-3(\delta_{ij}n_k+\delta_{ik}n_j
    +\delta_{jk}n_i)]/r^4`, contracted with the full quadrupole tensors.
    """
    r = np.linalg.norm(R)
    n = R / r
    companion = binary.masses[::-1]
    delta = np.eye(3)
    dT = (15 * np.einsum("i,j,k->ijk", n, n, n)
          - 3 * (np.einsum("ij,k->ijk", delta, n) + np.einsum("ik,j->ijk", delta, n)
                 + np.einsum("jk,i->ijk", delta, n))) / r**4
    Q = np.zeros((2, 3, 3))
    for A, sl in enumerate(binary.mode_slices):
        Q[A] = to_tensor(binary.coupling[sl] @ u[sl])
    dR = 0.5 * sum(companion[A] * np.einsum("ij,ijk->k", Q[A], dT) for A in range(2))
    field = np.stack([to_components(companion[A] * tidal_tensor(R)) for A in range(2)])
    return dR, 0.5 * binary.coupling[:, None] * field[binary.owner]


def hamiltonian_gradient(binary: Binary, y: np.ndarray):
    """``(dH/dR, dH/dV, dH/du, dH/dp)``; the interaction part from :func:`interaction_gradient`."""
    R, V, u, p = binary.layout.unpack(y)
    r = np.linalg.norm(R)
    dEint_dR, dEint_du = interaction_gradient(binary, R, u)
    return (np.prod(binary.masses) * R / r**3 + dEint_dR, binary.mu * V,
            binary.omega[:, None] ** 2 * u + dEint_du, p)


@needs_stars
@pytest.mark.parametrize("pid", list(PAIRS))
def test_energy_is_conserved_along_rhs(binaries, pid):
    r""":math:`\dot H=\nabla H\cdot f(y)=0` at generic states, each term of :math:`\nabla H` built here.

    Measured against the sum of the absolute values of the terms; the
    exchange between orbit and modes is checked to be non-trivial.
    """
    binary = binaries[pid]
    f = rhs(binary)
    for y in random_states(binary, seed=11).T:
        dy = f(0.0, y)
        grads = hamiltonian_gradient(binary, y)
        rates = binary.layout.unpack(dy)
        terms = [np.ravel(g_ * r_) for g_, r_ in zip(grads, rates)]
        total = sum(t.sum() for t in terms)
        scale = sum(np.abs(t).sum() for t in terms)
        assert abs(total) <= 1e-14 * scale
        if binary.n_modes:
            exchange = abs(terms[2].sum())
            assert exchange > 1e-8 * scale


@needs_stars
def test_tidal_force_is_minus_gradient_of_interaction(unequal):
    r""":math:`\mu\boldsymbol a_{\rm tide}=-\partial_{\boldsymbol R}E_{\rm int}` at fixed :math:`u`.

    This holds the tide alone to rounding; the full :math:`\dot H` test above
    is limited by the much larger Kepler power.
    """
    for y in random_states(unequal, seed=12).T:
        R, _, u, _ = unequal.layout.unpack(y)
        dEint_dR, dEint_du = interaction_gradient(unequal, R, u)
        tide = unequal.mu * tidal_acceleration(unequal, R, u)
        assert np.linalg.norm(tide + dEint_dR) <= 1e-14 * np.linalg.norm(dEint_dR)
        # and the mode force is -dH/du, with the canonical 1/2
        dH_du = unequal.omega[:, None] ** 2 * u + dEint_du
        force = mode_force(unequal, R, u)
        assert np.max(np.abs(force + dH_du)) <= 1e-14 * np.max(np.abs(dH_du))


#: Levi-Civita symbol.
EPSILON = np.zeros((3, 3, 3))
EPSILON[0, 1, 2] = EPSILON[1, 2, 0] = EPSILON[2, 0, 1] = 1.0
EPSILON[0, 2, 1] = EPSILON[2, 1, 0] = EPSILON[1, 0, 2] = -1.0


def mode_torque(u: np.ndarray, pdot: np.ndarray) -> np.ndarray:
    r""":math:`2\sum_n\epsilon_{kij}U_{n,i\ell}\dot P_{n,j\ell}`.

    The part of :math:`\dot{\boldsymbol J}_{\rm modes}` that comes from :math:`\dot p`.
    """
    U, Pdot = to_tensor(u, axis=1), to_tensor(pdot, axis=1)
    return 2 * np.einsum("kij,nil,njl->k", EPSILON, U, Pdot)


@needs_stars
@pytest.mark.parametrize("pid", list(PAIRS))
def test_angular_momentum_is_conserved_along_rhs(binaries, pid):
    r""":math:`\dot{\boldsymbol J}=0`, with :math:`\boldsymbol J=\mu\boldsymbol R\times\boldsymbol V
    +2\sum_n\epsilon_{kij}U_{n,i\ell}P_{n,j\ell}` (THEORY.md) written out here.

    Through the full right-hand side the balance is limited by the Kepler
    cross product :math:`\boldsymbol R\times\boldsymbol a_{\rm pm}`, zero only
    to rounding; with the tidal acceleration alone it closes to rounding of the
    tidal torque itself.
    """
    binary = binaries[pid]
    f = rhs(binary)
    for y in random_states(binary, seed=23).T:
        R, V, u, p = binary.layout.unpack(y)
        Rdot, Vdot, udot, pdot = binary.layout.unpack(f(0.0, y))
        orbital = binary.mu * (np.cross(Rdot, V) + np.cross(R, Vdot))
        modes = (2 * np.einsum("kij,nil,njl->k", EPSILON, to_tensor(udot, axis=1),
                               to_tensor(p, axis=1)) + mode_torque(u, pdot))
        scale = binary.mu * np.linalg.norm(R) * np.linalg.norm(Vdot)
        assert np.linalg.norm(orbital + modes) <= 1e-15 * scale
        if binary.n_modes:
            tide = binary.mu * np.cross(R, tidal_acceleration(binary, R, u))
            balance = tide + mode_torque(u, mode_force(binary, R, u))
            assert np.linalg.norm(balance) <= 1e-14 * np.linalg.norm(tide)


# ----------------------------------------------------------------------
# symmetries of the vector field
# ----------------------------------------------------------------------
def rotation(angle: float, axis) -> np.ndarray:
    """Rodrigues rotation matrix."""
    k = np.asarray(axis, dtype=float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def rotate_state(binary: Binary, y: np.ndarray, rot: np.ndarray) -> np.ndarray:
    r"""Vectors go to :math:`O\boldsymbol x`, every STF amplitude to :math:`OuO^{\sf T}`."""
    R, V, u, p = binary.layout.unpack(y)

    def stf(c):
        T = to_tensor(c, axis=1)
        return to_components(np.einsum("ia,naj,jb->nib", rot, T, rot.T), axis=1)

    return binary.layout.pack(rot @ R, rot @ V, stf(u), stf(p))


@needs_stars
def test_rhs_is_rotation_covariant(unequal):
    """f(O y) = O f(y) for a generic 3-D rotation (audit 30's axis and angle)."""
    rot = rotation(0.731, [0.39, -0.72, 0.57])
    f = rhs(unequal)
    for y in random_states(unequal, seed=13).T:
        want = rotate_state(unequal, f(0.0, y), rot)
        got = f(0.0, rotate_state(unequal, y, rot))
        assert blockwise_error(unequal, got, want) < 1e-14


@needs_stars
def test_rhs_is_time_reversible(unequal):
    r"""With :math:`\mathcal T(R,V,u,p)=(R,-V,u,-p)`: :math:`f(\mathcal Ty)=-\mathcal Tf(y)`.

    Exactly, bit for bit.
    """
    flip = np.ones(unequal.layout.size)
    flip[unequal.layout.V_slice] = flip[unequal.layout.p_slice] = -1.0
    f = rhs(unequal)
    for y in random_states(unequal, seed=14).T:
        assert np.array_equal(f(0.0, flip * y), -flip * f(0.0, y))


@needs_stars
def test_rhs_is_invariant_under_eigenfunction_normalisation(unequal):
    r"""Rescaling mode :math:`n` by :math:`a_n` (signed, :math:`10^{\pm3}`) leaves :math:`f` alone.

    ``u`` carries the sign of :math:`D`, so the canonical state itself is
    invariant (no supplied mode has :math:`D=0`). A pure sign flip of a body's
    eigenfunctions is bit-identical, as in the old code's test.
    """
    rng = np.random.default_rng(15)

    def factors(body):
        return rng.choice([-1, 1], body.n_modes) * 10 ** rng.uniform(-3, 3, body.n_modes)

    rescaled = Binary(unequal.body1.rescaled(factors(unequal.body1)),
                      unequal.body2.rescaled(factors(unequal.body2)))
    flipped = Binary(unequal.body1.rescaled(-np.ones(unequal.body1.n_modes)), unequal.body2)
    f, g, h = rhs(unequal), rhs(rescaled), rhs(flipped)
    for y in random_states(unequal, seed=16).T:
        assert blockwise_error(unequal, g(0.0, y), f(0.0, y)) < 1e-14
        assert np.array_equal(h(0.0, y), f(0.0, y))


def test_zero_overlap_mode_needs_the_sign_rule():
    r"""For :math:`D=0` (so :math:`{\rm sgn}=+1` and :math:`c=0`), a negative rescaling
    needs :math:`u'={\rm sgn}(a)u`, :math:`p'={\rm sgn}(a)p` (audit 32); the
    coupled mode stays invariant. Then :math:`f` transforms covariantly.
    """
    body = TidalBody(name="synthetic", mass=1.0, radius=0.1, n_pg=[-1, 0],
                     omega=[1.4, 3.1], norm=[1.0, 1.0], overlap=[0.0, 0.36],
                     xi_r_surface=[1.0, 1.0], xi_h_surface=[0.5, 0.5], U_bind=1.0, kind="all")
    binary = Binary(body, TidalBody.point_mass("companion", 0.7, 0.1))
    rescaled = Binary(body.rescaled([-2.0, -0.5]), binary.body2)
    assert np.array_equal(rescaled.coupling, binary.coupling)
    flip = np.ones(binary.layout.size)
    for block in (binary.layout.u_slice, binary.layout.p_slice):
        flip[block.start:block.start + 5] = -1.0
    rng = np.random.default_rng(24)
    f, g = rhs(binary), rhs(rescaled)
    for _ in range(4):
        y = np.concatenate([[0.6, 0.3, -0.2], rng.normal(size=3), 1e-3 * rng.normal(size=20)])
        assert np.allclose(g(0.0, flip * y), flip * f(0.0, y), rtol=1e-15, atol=0)


def homologous_body(body: TidalBody, a: float, b: float) -> TidalBody:
    r"""Masses times :math:`a`, lengths times :math:`b`.

    :math:`N`, :math:`D` and the eigenfunctions are unchanged.
    """
    tau = np.sqrt(b**3 / a)
    return TidalBody(name=body.name + "-homologous", mass=a * body.mass, radius=b * body.radius,
                     n_pg=body.n_pg, omega=body.omega / tau, norm=body.norm,
                     overlap=body.overlap, xi_r_surface=body.xi_r_surface,
                     xi_h_surface=body.xi_h_surface, U_bind=body.U_bind, kind=body.kind)


def homology_factors(binary: Binary, a: float, b: float) -> np.ndarray:
    r"""Per-component factors of :math:`(R,V,u,p)\to(bR,\sqrt{a/b}V,\sqrt ab\,u,ab^{-1/2}p)`."""
    s = np.empty(binary.layout.size)
    s[binary.layout.R_slice] = b
    s[binary.layout.V_slice] = np.sqrt(a / b)
    s[binary.layout.u_slice] = np.sqrt(a) * b
    s[binary.layout.p_slice] = a / np.sqrt(b)
    return s


@needs_stars
def test_rhs_obeys_newtonian_homology(unequal):
    r"""Scaling masses by :math:`a` and lengths by :math:`b` rescales time by :math:`\tau=\sqrt{b^3/a}`.

    Then :math:`f'(Sy)=S f(y)/\tau`, with :math:`S` the factors above (audit
    44, :math:`a=3.7`, :math:`b=1.6`); also :math:`\lambda'=b^5\lambda`,
    :math:`k_2'=k_2`.
    """
    a, b = 3.7, 1.6
    tau = np.sqrt(b**3 / a)
    scaled = Binary(homologous_body(unequal.body1, a, b), homologous_body(unequal.body2, a, b))
    S = homology_factors(unequal, a, b)
    f, g = rhs(unequal), rhs(scaled)
    for y in random_states(unequal, seed=17).T:
        assert blockwise_error(unequal, g(0.0, S * y), S * f(0.0, y) / tau) < 1e-14
    assert np.allclose(scaled.deformabilities, b**5 * unequal.deformabilities, rtol=1e-14)
    assert np.allclose([B.k2 for B in scaled.bodies], [B.k2 for B in unequal.bodies], rtol=1e-14)


@needs_stars
def test_exchanging_the_bodies(unequal):
    r"""``Binary(b2, b1)`` at :math:`(-R,-V)` with the mode blocks swapped is the same system."""
    swapped = Binary(unequal.body2, unequal.body1)
    first, second = unequal.mode_slices

    def swap(y):
        R, V, u, p = unequal.layout.unpack(y)
        return swapped.layout.pack(-R, -V, np.concatenate([u[second], u[first]]),
                                   np.concatenate([p[second], p[first]]))

    f, g = rhs(unequal), rhs(swapped)
    for y in random_states(unequal, seed=18).T:
        assert blockwise_error(swapped, g(0.0, swap(y)), swap(f(0.0, y))) < 1e-14


@needs_stars
def test_two_identical_quadrupoles_double_the_force(binaries):
    """Equal stars in equal mode states pull twice as hard as one deformable star (audit 47)."""
    two = binaries["equal_0p15"]
    one = binaries["0p15_pointmass"]
    rng = np.random.default_rng(19)
    for _ in range(4):
        R = rng.normal(size=3)
        R *= 3 * two.contact_radius / np.linalg.norm(R)
        u1 = static_response(one, R) * (1 + rng.normal(size=(one.n_modes, 5)))
        both = np.concatenate([u1, u1])
        single = tidal_acceleration(one, R, u1)
        assert np.allclose(tidal_acceleration(two, R, both), 2 * single, rtol=1e-14, atol=0)


@needs_stars
def test_backreaction_off_drops_only_the_orbital_tide(unequal):
    """Prescribed orbit: Vdot is Kepler's; the mode equations are untouched."""
    off = Binary(unequal.body1, unequal.body2, backreaction=False)
    f_on, f_off = rhs(unequal), rhs(off)
    for y in random_states(unequal, seed=20).T:
        R, _, u, _ = unequal.layout.unpack(y)
        assert np.array_equal(tidal_acceleration(off, R, u), np.zeros(3))
        on, without = f_on(0.0, y), f_off(0.0, y)
        kepler = point_mass_acceleration(unequal, R)
        assert np.allclose(without[3:6], kepler, rtol=1e-15, atol=0)
        assert not np.allclose(on[3:6], kepler, rtol=1e-12, atol=0)
        assert np.array_equal(without[6:], on[6:])
    many = f_off(0.0, random_states(unequal, seed=21))
    R = random_states(unequal, seed=21)[:3]
    assert np.allclose(many[3:6], point_mass_acceleration(unequal, R), rtol=1e-15, atol=0)
    # The static limit follows the same switch: the orbit feels Kepler's force only.
    r = 3 * unequal.contact_radius
    m1m2 = np.prod(unequal.masses)
    assert static_radial_force(off, r) == -m1m2 / r**2
    assert static_potential(off, r) == -m1m2 / r
    assert static_radial_force(unequal, r) < -m1m2 / r**2


@needs_stars
def test_point_mass_binary_has_no_modes(binaries):
    """Both bodies mode-less: state size 6, the Kepler problem."""
    body = binaries["0p15_pointmass"].body2
    kepler = Binary(body, body)
    y = np.array([1.0, 0.2, -0.3, 0.05, 0.4, 0.1])
    dy = rhs(kepler)(0.0, y)
    assert dy.shape == (6,)
    assert np.array_equal(dy[:3], y[3:])
    assert np.allclose(dy[3:], point_mass_acceleration(kepler, y[:3]), rtol=1e-15, atol=0)


# ----------------------------------------------------------------------
# the static limit
# ----------------------------------------------------------------------
@needs_stars
def test_static_response_is_the_mode_equilibrium(unequal):
    r"""At :math:`u^{\rm ad}` the mode force vanishes and :math:`Q_A=-\lambda_A\mathcal E_A`."""
    R = np.array([1.3, -0.4, 0.7])
    u = static_response(unequal, R)
    force = mode_force(unequal, R, u)
    restoring = np.max(np.abs(unequal.omega[:, None] ** 2 * u))
    assert np.max(np.abs(force)) <= 1e-15 * restoring
    Q = unequal.quadrupole_components(u)
    E = unequal.tidal_components(R)
    assert np.allclose(Q, -unequal.deformabilities[:, None] * E, rtol=1e-13, atol=0)


@needs_stars
@pytest.mark.parametrize("pid", list(PAIRS))
def test_force_at_fixed_modes_is_the_static_force(binaries, pid):
    r""":math:`\mu\,\boldsymbol a(\boldsymbol R,u^{\rm ad})=F_R\,\boldsymbol n`.

    Differentiate at fixed modes first, substitute the static response after.
    """
    binary = binaries[pid]
    rng = np.random.default_rng(22)
    for scale in (1.2, 2.0, 5.0):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        r = scale * binary.contact_radius
        R = r * n
        force = binary.mu * acceleration(binary, R, static_response(binary, R))
        F = static_radial_force(binary, r)
        assert np.allclose(force, F * n, rtol=1e-14, atol=1e-15 * abs(F))
        # The tide on its own (subtracting Kepler from F would cancel ~5 digits).
        tide = binary.mu * tidal_acceleration(binary, R, static_response(binary, R))
        strength = binary.masses[1] ** 2 * binary.deformabilities[0] \
            + binary.masses[0] ** 2 * binary.deformabilities[1]
        assert np.allclose(tide, -9 * strength / r**7 * n, rtol=1e-13, atol=0)


@needs_stars
def test_factor_of_two_trap(unequal):
    r"""Differentiating :math:`E_{\rm int}(R,u^{\rm ad}(R))` alone gives *twice* the tidal force.

    :math:`E_{\rm int}` at the static response is
    :math:`-\tfrac12\lambda\mathcal E:\mathcal E=-2C/R^6`;
    the restoring energy :math:`+C/R^6` takes back half. A central difference
    along a ray (a test-only derivative) makes the point without algebra.
    """
    n = np.array([0.36, -0.48, 0.8])

    def interaction(r):
        R = r * n
        Q = unequal.quadrupole_components(static_response(unequal, R))
        return 0.5 * np.sum(Q * unequal.tidal_components(R))

    r, h = 2.0 * unequal.contact_radius, 1e-4 * unequal.contact_radius
    naive = -(interaction(r + h) - interaction(r - h)) / (2 * h)
    R = r * n
    correct = unequal.mu * tidal_acceleration(unequal, R, static_response(unequal, R)) @ n
    assert correct < 0
    assert naive / correct == pytest.approx(2.0, rel=1e-6)


@needs_stars
def test_static_potential_is_H_at_the_static_response(unequal):
    r""":math:`U_{\rm eff}(R)` is the potential part of :math:`H` at :math:`u=u^{\rm ad}`, :math:`p=0`.

    And its slope is :math:`-F_R`.
    """
    for r in (1.1 * unequal.contact_radius, 3.0, 40.0):
        R = r * np.array([0.6, 0.0, 0.8])
        u = static_response(unequal, R)
        Q = unequal.quadrupole_components(u)
        potential = (-np.prod(unequal.masses) / r
                     + 0.5 * np.sum(unequal.omega[:, None] ** 2 * u * u)
                     + 0.5 * np.sum(Q * unequal.tidal_components(R)))
        assert static_potential(unequal, r) == pytest.approx(potential, rel=1e-14)
    r = np.linspace(1.2, 4.0, 9) * unequal.contact_radius
    h = 1e-5 * r
    slope = (static_potential(unequal, r + h) - static_potential(unequal, r - h)) / (2 * h)
    assert np.allclose(-slope, static_radial_force(unequal, r), rtol=1e-8)
    assert static_potential(unequal, r).shape == r.shape
