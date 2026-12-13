"""Match fourth-order stellar energy for one complete quadrupole multiplet.

Examples
  python build_quartic_couplings.py --star MAMS0p15Msun --closure fixed-gamma \
    --output data/nonlinear/MAMS0p15Msun-f-quartic-fixed-gamma.npz

For calibrated thermodynamics supply both --dgamma-file and --d2gamma-file.
Both derivatives are adiabatic at fixed entropy and composition, on star.r.
The profile matcher currently retains one radial multiplet, selected with
--radial-order (default zero, the f-mode). All five angular components remain.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from binary_tides import Star
from binary_tides.matching import load_thermodynamics
from binary_tides.quartic_matching import (match_quartic_couplings,
                                          match_quartic_fixed_gamma_closure)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--star",default="MAMS0p15Msun")
    parser.add_argument("--data-dir",type=Path)
    parser.add_argument("--thermodynamics-dir",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--angular-points",type=int,default=96)
    parser.add_argument("--radial-order",type=int,default=0)
    eos=parser.add_mutually_exclusive_group(required=True)
    eos.add_argument("--closure",choices=["fixed-gamma"])
    eos.add_argument("--dgamma-file",type=Path)
    parser.add_argument("--d2gamma-file",type=Path)
    args=parser.parse_args()
    if args.dgamma_file is not None and args.d2gamma_file is None:
        parser.error("A calibrated quartic EOS requires both --dgamma-file and --d2gamma-file")
    if args.closure is not None and args.d2gamma_file is not None:
        parser.error("--d2gamma-file cannot accompany an explicit fixed-gamma closure")
    star=Star.load(args.star,data_dir=args.data_dir,modes="all")
    selected=np.flatnonzero(star.n_pg==args.radial_order)
    if len(selected)!=1:
        parser.error("Requested radial order is not uniquely present in the stellar model")
    star=replace(star,**{name:getattr(star,name)[selected] for name in ("omega","n_pg","N","D","xi_r","xi_h")})
    if args.closure:
        coefficients,components=match_quartic_fixed_gamma_closure(
            star,args.thermodynamics_dir,angular_points=args.angular_points)
    else:
        p,g,metadata=load_thermodynamics(star,args.thermodynamics_dir)
        gp=np.load(args.dgamma_file,allow_pickle=False)
        gpp=np.load(args.d2gamma_file,allow_pickle=False)
        metadata.update({"eos_first_derivative_source":str(args.dgamma_file),
                         "eos_second_derivative_source":str(args.d2gamma_file),
                         "retained_subspace":"one complete radial l=2 multiplet, direct Galerkin restriction",
                         "omitted_modes_integrated_out":False,
                         "quartic_gravity_angular_points":args.angular_points})
        coefficients,components=match_quartic_couplings(
            star,p,g,gp,gpp,angular_points=args.angular_points,
            provenance=json.dumps(metadata,sort_keys=True))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    coefficients.save(args.output)
    total=float(components["quartic_K0000_total"])
    omega=float(star.omega[0])
    kappa=float(coefficients.kappa[0,0,0])
    ratio=kappa*kappa/(omega*omega*total) if total>0 else None
    report={"star":star.name,"mode_orders":star.n_pg.tolist(),
            "stellar_fingerprint":coefficients.fingerprint,
            "provenance":json.loads(coefficients.provenance),
            "beta":coefficients.beta.tolist(),"kappa":coefficients.kappa.tolist(),
            "quartic_convention":"V4=K0000*(sum_a u_a^2)^2/24 for one radial multiplet",
            "intrinsic_polynomial_coercive":bool(total>0),
            "isolated_kappa_squared_over_omega_squared_K0000":ratio,
            "isolated_origin_unique_global_minimum_certified":bool(ratio is not None and ratio<18),
            "isolated_no_extra_stationary_points_certified":bool(ratio is not None and ratio<16),
            "boundedness_scope":"retained stellar polynomial only, fixed separation excludes orbital collision",
            "calibration_limit":"a positive matched quartic does not validate large material strain",
            **{k:v.tolist() for k,v in components.items()}}
    args.output.with_suffix(".json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(f"Saved {args.output}; K0000={total:.12g}")


if __name__=="__main__":
    main()
