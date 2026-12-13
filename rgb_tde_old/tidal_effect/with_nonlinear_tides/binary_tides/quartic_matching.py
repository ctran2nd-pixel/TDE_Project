"""Fourth variations of a Newtonian stellar material-coordinate energy.

The matched archive path currently retains one complete radial l=2 multiplet.
Its five real angular components are all kept. General multi-radial quartic
vertices have additional angular invariants and are deliberately not inferred
from the single-multiplet coefficient. Low-level density and pair kernels are
valid for any supplied displacement field.
"""

from __future__ import annotations

import json

import numpy as np
from scipy.integrate import trapezoid

from .matching import canonical_eigenfunctions, load_thermodynamics, match_couplings
from .nonlinear import NonlinearCouplings
from .nonlinear_gravity import _prepare_profiles
from .nonlinear_pressure import _eos_profile, _real_array
from .tensors import BASIS


def quartic_pressure_density(gradient, pressure, gamma1, dgamma1_dlnrho,
                            d2gamma1_dlnrho2):
    """Return the homogeneous degree-four internal-energy density U4.

    ``gradient[...,i,j] = partial_j xi_i``. Thermodynamic inputs broadcast
    against its leading axes. Both adiabatic derivatives are explicit inputs.
    This is U4 itself, not the fourth derivative K = 24 U4 for one direction.
    """
    A = _real_array(gradient, "gradient")
    if A.shape[-2:] != (3, 3):
        raise ValueError("gradient must have final shape (3,3)")
    p = _real_array(pressure, "pressure")
    g = _real_array(gamma1, "gamma1")
    gp = _real_array(dgamma1_dlnrho, "dgamma1_dlnrho")
    gpp = _real_array(d2gamma1_dlnrho2, "d2gamma1_dlnrho2")
    if np.any(p < 0) or np.any(g <= 0):
        raise ValueError("pressure must be nonnegative and gamma1 positive")
    t1 = np.trace(A, axis1=-2, axis2=-1)
    t2 = np.einsum("...ij,...ji->...", A, A)
    t3 = np.einsum("...ij,...jk,...ki->...", A, A, A)
    return p / 24 * (
        (g * (g*g - 3*g + 3) + 3*(g-1)*gp + gpp) * t1**4
        + 6*(g*(g-2) + gp) * t1*t1*t2
        + 3*g*t2*t2 + 8*g*t1*t3
    )


def quartic_gravity_pair_kernel(separation, relative_displacement):
    """Return delta-xi^4 contracted with the fourth derivative of 1/d.

    The contribution to W4 is minus G/48 times the double mass integral of
    this kernel. Coincident samples with equal displacement are set to zero.
    This only omits a measure-zero point, with no softening of nearby pairs.
    """
    d = _real_array(separation, "separation")
    v = _real_array(relative_displacement, "relative_displacement")
    if d.shape[-1:] != (3,) or v.shape[-1:] != (3,):
        raise ValueError("separation and relative_displacement require final dimension 3")
    d, v = np.broadcast_arrays(d, v)
    length = np.linalg.norm(d, axis=-1)
    speed2 = np.sum(v*v, axis=-1)
    if np.any((length == 0) & (speed2 != 0)):
        raise ValueError("Coincident material points must have equal displacement")
    n = np.divide(d, length[..., None], out=np.zeros_like(d), where=length[..., None] > 0)
    along = np.sum(n*v, axis=-1)
    numerator = 105*along**4 - 90*along*along*speed2 + 9*speed2*speed2
    return np.divide(numerator, length**5, out=np.zeros_like(length), where=length > 0)


def _one_multiplet(radial, horizontal):
    radial = _real_array(radial, "radial")
    horizontal = _real_array(horizontal, "horizontal")
    if radial.ndim == 2 and radial.shape[0] == 1:
        radial = radial[0]
    if horizontal.ndim == 2 and horizontal.shape[0] == 1:
        horizontal = horizontal[0]
    if radial.ndim != 1 or horizontal.shape != radial.shape:
        raise ValueError("Quartic profile matching currently requires one complete radial l=2 multiplet")
    return radial, horizontal


def pressure_self_coupling(radius, pressure, gamma1, dgamma1_dlnrho,
                           d2gamma1_dlnrho2, radial, horizontal):
    """Return K0000 from pressure for one canonical quadrupole multiplet.

    The physical eigenfunction is radial*Y20*n + horizontal*grad_Omega Y20.
    Canonical normalization must be applied by the caller. Angular integration
    is exact polynomial quadrature. Radial derivatives and integration retain
    the supplied smooth grid and need resolution checks.
    """
    r = _real_array(radius, "radius")
    p = _real_array(pressure, "pressure")
    u, v = _one_multiplet(radial, horizontal)
    if r.ndim != 1 or len(r) < 3 or r[0] != 0 or np.any(np.diff(r) <= 0):
        raise ValueError("pressure matching needs a strictly increasing radial grid starting at zero")
    if p.shape != r.shape or u.shape != r.shape or np.any(p < 0):
        raise ValueError("pressure and eigenfunctions must match the radial grid")
    g = _eos_profile(gamma1, r, "gamma1")
    gp = _eos_profile(dgamma1_dlnrho, r, "dgamma1_dlnrho")
    gpp = _eos_profile(d2gamma1_dlnrho2, r, "d2gamma1_dlnrho2")
    scale = max(np.max(np.abs(u)), np.max(np.abs(v)), np.finfo(float).tiny)
    if max(abs(u[0]), abs(v[0])) > 128*np.finfo(float).eps*scale:
        raise ValueError("Regular l=2 eigenfunctions vanish at the center")
    du = np.gradient(u, r/r[-1], edge_order=2) / r[-1]
    dv = np.gradient(v, r/r[-1], edge_order=2) / r[-1]
    ur = np.divide(u, r, out=du.copy(), where=r > 0)
    vr = np.divide(v, r, out=dv.copy(), where=r > 0)
    coefficients = np.stack((du, dv, ur, vr), axis=-1)

    mu, w = np.polynomial.legendre.leggauss(10)
    n = np.stack((np.sqrt(1-mu*mu), np.zeros_like(mu), mu), axis=-1)
    T = BASIS[0]
    c = np.sqrt(15/(8*np.pi))
    nn = np.einsum("ai,aj->aij", n, n)
    P = np.eye(3)-nn
    s = np.einsum("ai,ij,aj->a", n, T, n)
    Y = c*s
    grad = 2*c*(n@T-s[:,None]*n)
    hessian = 2*c*(np.einsum("aij,jk,akl->ail", P,T,P)-s[:,None,None]*P)
    ng = np.einsum("ai,aj->aij",n,grad)
    matrices = np.stack((Y[:,None,None]*nn, ng.transpose(0,2,1),
                         ng+Y[:,None,None]*P, hessian-ng), axis=1)
    gradient = np.einsum("rx,axij->raij",coefficients,matrices)
    density = quartic_pressure_density(gradient, p[:,None], g[:,None],
                                       gp[:,None], gpp[:,None])
    angular = np.sum(density*(2*np.pi*w)[None,:],axis=1)
    return float(24*trapezoid(r*r*angular,r))


def _trapezoid_weights(r):
    dr=np.diff(r)
    w=np.empty_like(r)
    w[0],w[-1]=dr[0]/2,dr[-1]/2
    w[1:-1]=(dr[:-1]+dr[1:])/2
    return w


def gravity_self_coupling(radius, rho, radial, horizontal, *, angular_points=64,
                          gravitational_constant=1.0):
    """Return the complete self-gravity K0000 for one l=2 multiplet.

    Common pair orientation is integrated analytically using the unique
    symmetric quartic invariant of one STF tensor. Only two radial integrals
    and one relative-angle integral remain. With mu=1-2t^2, the angular measure
    4t dt cancels the integrable diagonal endpoint singularity. No Cowling
    approximation, force softening, background differentiation, or density
    surface extrapolation is used. Radial weights are trapezoidal, including
    one-sided density interfaces with continuous displacement.
    """
    u,v=_one_multiplet(radial,horizontal)
    r,density,u,v=_prepare_profiles(radius,rho,u[None,:],v[None,:])
    u,v=u[0],v[0]
    jumps=np.flatnonzero(np.diff(r)==0)
    if jumps.size:
        scale=max(float(np.max(np.abs(v))),np.finfo(float).tiny)
        if not np.allclose(v[jumps],v[jumps+1],rtol=5e-8,atol=5e-12*scale):
            raise ValueError("Quartic pair matching requires continuous displacement across density interfaces")
    if not isinstance(angular_points,(int,np.integer)) or angular_points < 8:
        raise ValueError("angular_points must be an integer of at least 8")
    if not np.isfinite(gravitational_constant) or gravitational_constant < 0:
        raise ValueError("gravitational_constant must be finite and nonnegative")
    if gravitational_constant == 0:
        return 0.0
    nodes,weights=np.polynomial.legendre.leggauss(angular_points)
    t=(nodes+1)/2
    angular_weight=2*t*weights
    mu=1-2*t*t
    n=np.stack((np.sqrt(1-mu*mu),np.zeros_like(mu),mu),axis=-1)
    n0=np.array([0.0,0.0,1.0])
    c=np.sqrt(15/(8*np.pi))
    s=np.einsum("ti,aij,tj->ta",n,BASIS,n)
    bn=np.einsum("aij,tj->tia",BASIS,n)
    s0=np.einsum("i,aij,j->a",n0,BASIS,n0)
    bn0=np.einsum("aij,j->ia",BASIS,n0)
    source=c*((u-2*v)[:,None,None,None]*s[None,:,None,:]*n[None,:,:,None]
              +2*v[:,None,None,None]*bn[None,:,:,:])
    target=c*((u-2*v)[:,None,None]*s0[None,None,:]*n0[None,:,None]
              +2*v[:,None,None]*bn0[None,:,:])
    mass_weight=_trapezoid_weights(r)*density*r*r
    total=0.0
    for i in range(1,len(r)):
        if mass_weight[i] == 0:
            continue
        d=r[i]*n0[None,None,:]-r[:i+1,None,None]*n[None,:,:]
        length=np.linalg.norm(d,axis=-1)
        direction=d/length[...,None]
        D=target[i][None,None,:,:]-source[:i+1]
        C=np.einsum("...ia,...ja->...ij",D,D)
        tr=np.trace(C,axis1=-2,axis2=-1)
        tr2=np.einsum("...ij,...ji->...",C,C)
        Cw=np.einsum("...ij,...j->...i",C,direction)
        s2=np.einsum("...i,...i->...",direction,Cw)
        wC2w=np.einsum("...i,...i->...",Cw,Cw)
        numerator=315*s2*s2-90*s2*tr-180*wC2w+9*tr*tr+18*tr2
        angular=np.sum(numerator/(35*length**5)*angular_weight[None,:],axis=1)
        pair_weights=2*mass_weight[:i+1].copy()
        pair_weights[-1]*=0.5
        total += mass_weight[i]*np.dot(pair_weights,angular)
    return float(-4*np.pi*np.pi*gravitational_constant*total)


def isotropic_quartic_tensor(diagonal_coefficient):
    """K_abcd for one STF multiplet from its diagonal coefficient K0000.

    This gives V4=K0000*(u.u)^2/24. Its sign determines coercivity for one
    multiplet. Positive semidefiniteness of a multi-multiplet tensor is a
    different problem and is not certified by this helper.
    """
    coefficient=float(diagonal_coefficient)
    if not np.isfinite(coefficient):
        raise ValueError("diagonal_coefficient must be finite")
    delta=np.eye(5)
    return coefficient/3*(np.einsum("ab,cd->abcd",delta,delta)
                          +np.einsum("ac,bd->abcd",delta,delta)
                          +np.einsum("ad,bc->abcd",delta,delta))


def match_quartic_couplings(star, pressure, gamma1, dgamma1_dlnrho,
                            d2gamma1_dlnrho2, *, angular_points=64, provenance=""):
    """Match cubic and quartic terms for one retained radial l=2 multiplet."""
    if len(star.omega) != 1:
        raise ValueError("Quartic stellar matching currently requires exactly one radial l=2 multiplet")
    cubic,components=match_couplings(star,pressure,gamma1,dgamma1_dlnrho,
                                   provenance=provenance)
    radial,horizontal=canonical_eigenfunctions(star)
    radius=star.radius*star.r
    kp=pressure_self_coupling(radius,pressure,gamma1,dgamma1_dlnrho,
                             d2gamma1_dlnrho2,radial,horizontal)
    kg=gravity_self_coupling(radius,star.rho,radial,horizontal,
                            angular_points=angular_points)
    quartic=isotropic_quartic_tensor(kp+kg)
    result=NonlinearCouplings.from_star(star,cubic.kappa,cubic.beta,
                                       quartic=quartic,provenance=provenance)
    components.update({"quartic_K0000_pressure":np.asarray(kp),
                       "quartic_K0000_gravity":np.asarray(kg),
                       "quartic_K0000_total":np.asarray(kp+kg)})
    return result,components


def match_quartic_fixed_gamma_closure(star,thermodynamics_directory=None,*,
                                     angular_points=64):
    """Explicit material-polytrope EOS closure with both adiabatic derivatives zero."""
    p,g,metadata=load_thermodynamics(star,thermodynamics_directory)
    metadata.update({
        "eos_closure":"fixed Gamma1 per material element, both first and second adiabatic density derivatives zero",
        "calibration_status":"assumed nonlinear EOS completion of MESA linear data",
        "retained_subspace":"one complete radial l=2 multiplet, direct Galerkin restriction",
        "omitted_modes_integrated_out":False,
        "quartic_gravity_method":"analytic common-orientation average and relative-angle Gaussian quadrature",
        "quartic_gravity_angular_points":int(angular_points),
    })
    return match_quartic_couplings(star,p,g,np.zeros_like(g),np.zeros_like(g),
        angular_points=angular_points,provenance=json.dumps(metadata,sort_keys=True))
