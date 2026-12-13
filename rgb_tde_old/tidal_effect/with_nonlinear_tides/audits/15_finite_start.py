"""Audit finite incoming radius at identical outgoing radii using current solver RHS."""
import sys,json,hashlib,time
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
HERE=Path(__file__).resolve().parent
REPO=HERE.parent/'PerTDE-binary'
sys.path.insert(0,str(REPO))
from binary_tides import Star,BinaryTideCalculator,TIME_SI
star=Star.load('MAMS0p15Msun',modes='all')
calc=BinaryTideCalculator(star,star)
rdyn=star.radius
tdyn=np.sqrt(star.radius**3/star.mass)
vinf=.02*np.sqrt(star.mass/star.radius)
rp=3*star.radius
rows=[]
settings={'solver_sha256':hashlib.sha256((REPO/'binary_tides.py').read_bytes()).hexdigest(),'masses_msun':[star.mass]*2,'radius_rsun':star.radius,'tdyn':tdyn,'vinf':vinf,'rp':rp,'rtol':1e-10,'atol':2e-13,'max_step':.25*tdyn,'mode_orders':star.n_pg.tolist(),'units':'G=M_sun=R_sun=1'}
for start_factor in (30,60,120):
    y0=calc.encounter_initial_state(rp,vinf,start_factor*rdyn)
    events=[]
    for out_factor in (30,60,120):
        def ev(t,y,rf=out_factor):
            return np.linalg.norm(y[:3])-rf*rdyn
        ev.direction=1
        ev.terminal=(out_factor==120)
        events.append(ev)
    def peri(t,y):return np.dot(y[:3],y[3:6])
    peri.direction=1
    peri.terminal=False
    events.append(peri)
    start=time.perf_counter()
    sol=solve_ivp(calc.rhs,(0,5000*tdyn),y0,method='DOP853',rtol=1e-10,atol=2e-13,max_step=.25*tdyn,events=events,dense_output=True)
    assert sol.success and len(sol.t_events[2]),sol.message
    ts=np.linspace(0,sol.t[-1],1201)
    ys=sol.sol(ts)
    ds=calc.diagnostics(ts,ys)
    Eerr=np.max(np.abs(ds['E_total']-ds['E_total'][0]))
    Jerr=np.max(np.linalg.norm(ds['J_total']-ds['J_total'][0],axis=1))/np.linalg.norm(ds['J_total'][0])
    np.savez_compressed(HERE/f'15_finite_start_R0_{start_factor}.npz',t=ts,y=ys,**{f'diag_{k}':v for k,v in ds.items()})
    for out_factor,times,states in zip((30,60,120),sol.t_events[:3],sol.y_events[:3]):
        assert len(times)==1,(start_factor,out_factor,times)
        d=calc.diagnostics(np.array([times[0]]),states[0][:,None])
        row={'R0_over_Rstar':start_factor,'Rout_over_Rstar':out_factor,'outbound_time_over_tdyn':float(times[0]/tdyn),'E_orb':float(d['E_orb'][0]),'E_modes':float(d['E_modes'][0].sum()),'E_int':float(d['E_interaction'][0]),'E_total':float(d['E_total'][0]),'E_initial':float(ds['E_total'][0]),'capture_binding_margin':float(-d['E_orb'][0]),'abs_Eint_over_capture_binding':float(abs(d['E_interaction'][0]/d['E_orb'][0])),'max_abs_energy_error':float(Eerr),'relative_J_error':float(Jerr),'actual_rp_over_Rstar':float(np.linalg.norm(sol.y_events[3][0,:3])/rdyn),'nfev':sol.nfev,'runtime_s':time.perf_counter()-start}
        rows.append(row)
    print(json.dumps(rows[-3:]),flush=True)
(HERE/'15_finite_start.json').write_text(json.dumps({'settings':settings,'results':rows},indent=2)+'\n')
import csv
with (HERE/'15_finite_start.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
