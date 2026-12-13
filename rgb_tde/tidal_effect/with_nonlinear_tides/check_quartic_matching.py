"""Reproduce quadrature convergence for the delivered single-multiplet match."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from binary_tides import Star
from binary_tides.matching import canonical_eigenfunctions,load_thermodynamics
from binary_tides.quartic_matching import pressure_self_coupling,gravity_self_coupling


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("docs/quartic-matching-convergence.json"))
    args=parser.parse_args()
    star=Star.load("MAMS0p15Msun",modes="f")
    p,g,_=load_thermodynamics(star)
    u,v=canonical_eigenfunctions(star)
    r=star.radius*star.r
    profiles=[p,g,star.rho,u[0],v[0]]
    grids=[("coarse-4",r[np.unique(np.r_[np.arange(0,len(r),4),len(r)-1])]),
           ("coarse-2",r[np.unique(np.r_[np.arange(0,len(r),2),len(r)-1])]),
           ("original",r),("midpoints",np.sort(np.r_[r,(r[1:]+r[:-1])/2]))]
    radial=[]
    for name,x in grids:
        pp,gg,density,uu,vv=[PchipInterpolator(r,a)(x) for a in profiles]
        kp=pressure_self_coupling(x,pp,gg,0,0,uu,vv)
        kg=gravity_self_coupling(x,density,uu,vv,angular_points=96)
        radial.append(dict(grid=name,n_radius=len(x),pressure=kp,gravity=kg,total=kp+kg))
    angular=[dict(n=n,gravity=gravity_self_coupling(r,star.rho,u,v,angular_points=n))
             for n in (32,64,96)]
    synthetic=[]
    for n in (41,81,161):
        x=np.linspace(0,1,n)
        kp=pressure_self_coupling(x,np.ones_like(x),5/3,0,0,2*x,x)
        kg=gravity_self_coupling(x,np.ones_like(x),2*x,x,angular_points=96)
        synthetic.append(dict(n_radius=n,pressure=kp,gravity=kg,
            pressure_exact=375/np.pi,gravity_exact=-24/7,
            pressure_relative_error=abs(kp/(375/np.pi)-1),
            gravity_relative_error=abs(kg/(-24/7)-1)))
    report=dict(star=star.name,radial_convergence=radial,angular_convergence=angular,
        synthetic_uniform_affine_convergence=synthetic,
        scope="Stellar grid refinement interpolates existing profiles and is not an independent stellar-structure calculation. Synthetic affine coefficients have exact analytic references.")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(f"Saved {args.output}")


if __name__=="__main__":
    main()
