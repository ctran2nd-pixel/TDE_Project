"""Independent saved-state check, without solver diagnostics or metadata inputs."""
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent
if not (ROOT/'data/MAMS0p15Msun.npz').exists():
    ROOT = ROOT/'PerTDE-binary'
model = np.load(ROOT/'data/MAMS0p15Msun.npz', allow_pickle=False)
m = float(model['mass_msun'])
rs = float(model['radius_rsun'])
mu = m/2
w = np.tile(model['omega'], 2)
coupling = np.tile(np.sqrt(32*np.pi/15*m*rs**2*model['D']**2/model['N']), 2)
k = len(w)
b = np.zeros((5,3,3))
b[0] = np.diag([-1,-1,2])/np.sqrt(6)
b[1] = np.diag([1,-1,0])/np.sqrt(2)
for a,(i,j) in enumerate([(0,1),(0,2),(1,2)], 2):
    b[a,i,j] = b[a,j,i] = 1/np.sqrt(2)
G = 6.67430e-11
MS = 1.988409870698051e30
RS = 6.957e8
tu = np.sqrt(RS**3/(G*MS))
eu = G*MS**2/RS
estar = m*m/rs

def check(name):
    d = np.load(ROOT/'results'/f'{name}.npz', allow_pickle=False)
    y,t = d['y'],d['t']
    pos,vel = y[:3].T,y[3:6].T
    R = np.linalg.norm(pos,axis=1)
    nhat = pos/R[:,None]
    Eorb = mu*np.sum(vel**2,axis=1)/2-m*m/R
    Jorb = mu*np.cross(pos,vel)
    if y.shape[0] > 6:
        u = y[6:6+5*k].T.reshape(-1,k,5)
        p = y[6+5*k:].T.reshape(-1,k,5)
        um = np.einsum('tka,aij->tkij',u,b)
        pm = np.einsum('tka,aij->tkij',p,b)
        en = np.sum(pm**2+w[None,:,None,None]**2*um**2,axis=(2,3))/2
        Estar = np.stack([en[:,:k//2].sum(axis=1),en[:,k//2:].sum(axis=1)],axis=1)
        Q = np.stack([np.einsum('k,tkij->tij',coupling[:k//2],um[:,:k//2]),
                      np.einsum('k,tkij->tij',coupling[k//2:],um[:,k//2:])],axis=1)
        field = m/R[:,None,None]**3*(np.eye(3)[None,:,:]-3*nhat[:,:,None]*nhat[:,None,:])
        Eint = np.einsum('tAij,tij->t',Q,field)/2
        # Explicit column angular momenta avoid copying diagnostic contraction.
        Jmode = sum(2*np.cross(um[:,:,:,column],pm[:,:,:,column]).sum(axis=1)
                    for column in range(3))
    else:
        Eint = np.zeros(len(t))
        Estar = np.zeros((len(t),2))
        Jmode = np.zeros_like(Jorb)
    H = Eorb+Estar.sum(axis=1)+Eint
    J = Jorb+Jmode
    Herr = float(abs(H-H[0]).max())
    exchange = max(abs(Eorb-Eorb[0]).max(), abs(Estar.sum(axis=1)-Estar[0].sum()).max())
    vr = np.sum(nhat*vel,axis=1)
    cross = np.flatnonzero((vr[:-1]<0)&(vr[1:]>=0))
    spl = CubicHermiteSpline(t,pos,vel,axis=0)
    roots = [brentq(lambda a: float(np.dot(spl(a),spl(a,1))), t[i],t[i+1]) for i in cross]
    angles = np.unwrap([np.arctan2(spl(tt)[1],spl(tt)[0]) for tt in roots])
    de = {key:float(np.max(abs(val-d['diag_'+key]))) for key,val in
          [('E_orb',Eorb),('E_interaction',Eint),('E_modes',Estar),('E_total',H),('J_total',J)]}
    lam = np.sum(coupling[:k//2]**2/(2*w[:k//2]**2))
    phase_bound = float(np.sum(np.sqrt(6*m*m*lam*Estar[-1]/R[-1]**6)))
    val = dict(name=name, mass=m,radius=rs,mode_count=int(k if y.shape[0]>6 else 0),
               duration_hours=float((t[-1]-t[0])*tu/3600),
               initial_separation_rstar=float(R[0]/rs),final_separation_rstar=float(R[-1]/rs),
               incoming_radial_velocity=float(vr[0]),outgoing_radial_velocity=float(vr[-1]),
               E_orb_initial=float(Eorb[0]), E_orb_final=float(Eorb[-1]),
               E_orb_initial_stellar=float(Eorb[0]/estar), E_orb_final_stellar=float(Eorb[-1]/estar),
               E_orb_max=float(Eorb.max()), E_mode_out=float(Estar[-1].sum()),
               E_mode_out_J=float(Estar[-1].sum()*eu),E_int_out=float(Eint[-1]),
               H_initial=float(H[0]), H_max_abs_error=Herr,
               H_error_exchange=Herr/float(exchange) if exchange else None,
               J_relative_max_error=float(np.linalg.norm(J-J[0],axis=1).max()/np.linalg.norm(J[0])),
               independent_pericenter_count=len(roots),
               independent_first_pericenter_rstar=float(np.linalg.norm(spl(roots[0]))/rs) if roots else None,
               independent_mean_advance_degrees=float(np.rad2deg(np.diff(angles).mean())) if len(roots)>1 else None,
               phase_interaction_bound=phase_bound,
               phase_endpoint_Eorb_upper=float(Eorb[-1]+Eint[-1]+phase_bound+10*Herr),
               agreement_with_saved_diagnostics=de)
    if name=='binary':
        initial_a=-m*m/(2*Eorb[0])
        p0=2*np.pi*np.sqrt(initial_a**3/(2*m))
        val['independently_inferred_initial_a_rstar']=float(initial_a/rs)
        val['initial_Kepler_periods_integrated']=float((t[-1]-t[0])/p0)
    return val

out={name:check(name) for name in ['binary','capture','binary_point_mass','capture_point_mass']}
(Path(__file__).with_name('64_final_science_claims.json')).write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
