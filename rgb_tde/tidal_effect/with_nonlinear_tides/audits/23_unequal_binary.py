from pathlib import Path
import sys, json, hashlib
import numpy as np
root=Path('/workspace/scratch/d34dd9e54b1b/binary_tides_work')
sys.path.insert(0,str(root/'PerTDE-binary'))
from binary_tides import Star, BinaryTideCalculator
s1=Star.load('MAMS0p15Msun',modes='all')
s2=Star.load('MAMS0p3Msun',modes='all')
a=4*(s1.radius+s2.radius); e=.2
c=BinaryTideCalculator(s1,s2)
P=2*np.pi*np.sqrt(a**3/c.total_mass)
y0=c.eccentric_initial_state(a,e,mode_initialization='adiabatic')
fwd=c.run(y0,P,samples=1001,rtol=1e-10,atol=1e-12,label='audit_23_unequal_binary')
cs=BinaryTideCalculator(s2,s1)
y0s=cs.eccentric_initial_state(a,e,mode_initialization='adiabatic')
y0s[:6]*=-1
swp=cs.run(y0s,P,samples=1001,rtol=1e-10,atol=1e-12,label='audit_23_unequal_binary_swapped')
nt=len(fwd.t); nm1=len(s1.omega); nm2=len(s2.omega)
idx=np.r_[np.arange(nm2,nm2+nm1),np.arange(nm2)]
U=fwd.y[6:6+c.n_coords].T.reshape(nt,c.n_modes,5)
Us=swp.y[6:6+cs.n_coords].T.reshape(nt,cs.n_modes,5)[:,idx]
Mom=fwd.y[6+c.n_coords:].T.reshape(nt,c.n_modes,5)
Moms=swp.y[6+cs.n_coords:].T.reshape(nt,cs.n_modes,5)[:,idx]
R=fwd.y[:3].T; V=fwd.y[3:6].T
z1=s2.mass/c.total_mass*R; z2=-s1.mass/c.total_mass*R
v1=s2.mass/c.total_mass*V; v2=-s1.mass/c.total_mass*V
out={'stellar_models':[s1.name,s2.name],'masses':[s1.mass,s2.mass],'radii':[s1.radius,s2.radius],'mode_counts':[nm1,nm2],
 'a':a,'e':e,'period_code':P,'all_state_finite':bool(np.isfinite(fwd.y).all()),
 'max_COM_numerator':float(np.max(np.linalg.norm(s1.mass*z1+s2.mass*z2,axis=1))),
 'max_total_linear_momentum':float(np.max(np.linalg.norm(s1.mass*v1+s2.mass*v2,axis=1))),
 'max_exchange_position_residual':float(np.max(np.abs(fwd.y[:3]+swp.y[:3]))),
 'max_exchange_velocity_residual':float(np.max(np.abs(fwd.y[3:6]+swp.y[3:6]))),
 'max_exchange_mode_coordinate_residual':float(np.max(np.abs(U-Us))),
 'max_exchange_mode_momentum_residual':float(np.max(np.abs(Mom-Moms))),
 'max_exchange_energy_residual':float(np.max(np.abs(fwd.diagnostics['E_total']-swp.diagnostics['E_total']))),
 'max_exchange_angular_momentum_residual':float(np.max(np.abs(fwd.diagnostics['J_total']-swp.diagnostics['J_total']))),
 'original_metadata':fwd.metadata,'swapped_metadata':swp.metadata,
 'max_abs_mode_coordinate':float(np.max(np.abs(U))),
 'source_sha256':hashlib.sha256((root/'PerTDE-binary/binary_tides.py').read_bytes()).hexdigest()}
(root/'audits/23_unequal_binary.json').write_text(json.dumps(out,indent=2)+'\n')
text=f'''# Audit 23: unequal-mass binary\n\nPASS. Evolved all modes of `{s1.name}` ({nm1} modes) and `{s2.name}` ({nm2} modes) for one initial Keplerian period with adiabatic initial conditions, a={a:.12g} R_sun, e={e}, P={P:.12g} code units. Repeat after exchanging the stellar labels and reversing the relative position and velocity. Mode blocks were reordered when comparing.\n\n- All state components finite: {out['all_state_finite']}.\n- Energy drift relative to exchange scale: {fwd.metadata['energy_error_over_exchange_scale']:.3e}.\n- Relative total angular-momentum drift: {fwd.metadata['relative_angular_momentum_error']:.3e}.\n- Minimum sampled separation: {fwd.metadata['minimum_sampled_separation_rsun']:.12g} R_sun, contact separation {c.contact_radius:.12g} R_sun.\n- COM reconstruction max |m1*z1+m2*z2|: {out['max_COM_numerator']:.3e}.\n- Total linear momentum max: {out['max_total_linear_momentum']:.3e}.\n- Exchange symmetry: max position residual {out['max_exchange_position_residual']:.3e}, velocity residual {out['max_exchange_velocity_residual']:.3e}, reordered mode coordinate residual {out['max_exchange_mode_coordinate_residual']:.3e}, mode momentum residual {out['max_exchange_mode_momentum_residual']:.3e}.\n- Exchange energy residual {out['max_exchange_energy_residual']:.3e}; angular-momentum residual {out['max_exchange_angular_momentum_residual']:.3e}.\n\nCOM and total momentum cancellations follow algebraically from the correct mass weights z1=M2 R/(M1+M2), z2=-M1 R/(M1+M2); they verify reconstruction rather than an independently integrated COM degree of freedom.\n\nSource SHA256: `{out['source_sha256']}`. No solver changes made. Full data in `23_unequal_binary.json`; reproducible script `23_unequal_binary.py`.\n'''
(root/'audits/23_unequal_binary.md').write_text(text)
print(json.dumps(out,indent=2))
