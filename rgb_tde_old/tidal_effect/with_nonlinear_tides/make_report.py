"""Build an offline HTML viewer from the saved, coupled numerical trajectories.

The viewer uses real sampled states. Surface points use the original stellar
eigenfunctions and the same STF normalization as ``binary_tides/system.py``. No new
orbit is integrated, no post-capture return is extrapolated, and displacement
is not visually amplified. Run again after regenerating ``results/*.npz``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from binary_tides import BASIS, BinaryTideCalculator, Star


def compact(values):
    """Seven significant digits for drawing, never for reported diagnostics."""
    values = np.asarray(values)
    if not np.all(np.isfinite(values)):
        raise ValueError("Nonfinite values cannot be embedded in the viewer")
    return json.loads(
        np.array2string(
            values,
            threshold=values.size + 1,
            separator=",",
            formatter={"float_kind": lambda x: format(float(x), ".7g")},
            max_line_width=100000000,
        )
    )


def load_case(directory: Path, key: str, maximum_frames=2401):
    meta = json.loads((directory / f"{key}.json").read_text())
    stars = [Star.load(name) for name in meta["star_names"]]
    for star, orders in zip(stars, meta["mode_orders"]):
        keep = np.isin(star.n_pg, orders)
        star.omega, star.n_pg, star.N, star.D = (
            getattr(star, field)[keep] for field in ("omega", "n_pg", "N", "D")
        )
        star.xi_r, star.xi_h = star.xi_r[keep], star.xi_h[keep]
    calc = BinaryTideCalculator(*stars)
    radius = stars[0].radius
    energy_unit = stars[0].mass ** 2 / radius
    with np.load(directory / f"{key}.npz", allow_pickle=False) as raw:
        data = {name: raw[name] for name in raw.files}
    indices = np.unique(
        np.rint(np.linspace(0, len(data["t"]) - 1, min(maximum_frames, len(data["t"])))).astype(
            int
        )
    )
    t = data["t"][indices]
    y = data["y"][:, indices]
    u = y[6 : 6 + calc.n_coords].T.reshape(len(t), calc.n_modes, 5)
    radial, horizontal = [], []
    for a, star in enumerate(stars):
        norm = np.sqrt((8 * np.pi / 15) * star.mass * star.radius**2 * star.N)
        q = u[:, calc.owner == a] * (np.where(star.D < 0, -1.0, 1.0) / norm)[None, :, None]
        radial.append(np.einsum("tka,k->ta", q, star.xi_r[:, -1]))
        horizontal.append(np.einsum("tka,k->ta", q, star.xi_h[:, -1]))
    error = data["diag_E_total"] - data["diag_E_total"][0]
    j0 = np.linalg.norm(data["diag_J_total"][0])
    jerror = np.linalg.norm(data["diag_J_total"] - data["diag_J_total"][0], axis=1) / j0
    meta["viewer_energy_unit_joule"] = energy_unit * meta["energy_unit_joule"]
    meta["viewer_E_orb_initial"] = float(data["diag_E_orb"][0] / energy_unit)
    meta["viewer_E_orb_final"] = float(data["diag_E_orb"][-1] / energy_unit)
    meta["viewer_max_energy_error_over_Estar"] = float(np.max(np.abs(error)) / energy_unit)
    meta["viewer_max_angular_momentum_error"] = float(np.max(jerror))
    meta["viewer_samples"] = len(t)
    meta["source_samples"] = len(data["t"])
    meta["viewer_pericenter_hours"] = [
        v * meta["time_unit_seconds"] / 3600 for v in meta["pericenter_times"]
    ]
    meta["viewer_rmin_over_Rstar1"] = (
        min(meta["pericenter_radii_rsun"]) / radius
        if meta["pericenter_radii_rsun"]
        else float(data["diag_separation"].min() / radius)
    )
    pm_path = directory / f"{key}_point_mass.npz"
    point_mass = None
    if pm_path.exists():
        with np.load(pm_path, allow_pickle=False) as pm:
            pi = np.unique(
                np.rint(
                    np.linspace(0, len(pm["t"]) - 1, min(maximum_frames, len(pm["t"])))
                ).astype(int)
            )
            point_mass = {
                "hours": compact(pm["t"][pi] * meta["time_unit_seconds"] / 3600),
                "r": compact(pm["y"][:3, pi].T / radius),
                "Eorb": compact(pm["diag_E_orb"][pi] / energy_unit),
            }
    return {
        "meta": meta,
        "hours": compact(t * meta["time_unit_seconds"] / 3600),
        "r": compact(y[:3].T / radius),
        "radial": compact(np.stack(radial, axis=1)),
        "horizontal": compact(np.stack(horizontal, axis=1)),
        "separation": compact(data["diag_separation"][indices] / radius),
        "Eorb": compact(data["diag_E_orb"][indices] / energy_unit),
        "Emodes": compact(data["diag_E_modes"][indices].sum(axis=1) / energy_unit),
        "Eint": compact(data["diag_E_interaction"][indices] / energy_unit),
        "deltaH": compact(error[indices] / energy_unit),
        "deltaJ": compact(jerror[indices]),
        "pointMass": point_mass,
    }


HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PerTDE 双星与动力学潮汐</title>
<style>
:root{--ink:#172832;--sub:#627077;--line:#dce4e5;--paper:#f3f5f3;--blue:#167f99;--gold:#f0a654;--a:#49c4dd;--b:#ffb86b}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font-family:system-ui,-apple-system,"Segoe UI","Noto Sans CJK SC",sans-serif;line-height:1.6}main{max-width:1320px;margin:auto;padding:38px 26px 52px}.eyebrow{font-size:11px;font-weight:800;letter-spacing:.17em;color:var(--blue)}h1{font-size:38px;letter-spacing:-.03em;line-height:1.25;margin:10px 0 12px}p{margin:0}.intro{color:var(--sub);max-width:920px}.top{display:flex;justify-content:space-between;gap:20px;align-items:center;margin-bottom:26px}.tag{border:1px solid #c7dadb;border-radius:100px;padding:8px 13px;color:#497277;font-size:12px;white-space:nowrap}.tabs{display:flex;gap:8px;border-bottom:1px solid var(--line);padding-bottom:14px;margin-bottom:18px}button,select{font:inherit;cursor:pointer;border:1px solid var(--line);background:white;border-radius:8px;color:var(--ink);padding:7px 12px}button:hover{border-color:var(--blue)}button.active{background:var(--ink);color:white;border-color:var(--ink)}.note{background:#e6efed;border-left:3px solid #418d8e;padding:15px 18px;margin-bottom:18px;font-size:14px;min-height:78px}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}.card{background:white;border:1px solid var(--line);padding:16px 18px;border-radius:10px}.k{font-size:11px;letter-spacing:.035em;color:var(--sub)}.v{font-size:25px;font-variant-numeric:tabular-nums;font-weight:650;line-height:1.35;margin:6px 0 3px}.detail{font-size:12px;color:var(--sub)}.layout{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(320px,1fr);gap:16px}.panel{background:white;border:1px solid var(--line);border-radius:11px;overflow:hidden}.head{display:flex;align-items:center;justify-content:space-between;padding:13px 17px;font-size:14px;font-weight:650;gap:10px}.head label{font-size:12px;font-weight:400}.dark{background:#10212d;color:#eef6f8;border-color:#243944}.canvaswrap{position:relative;height:420px}.canvaswrap.small{height:260px}canvas{width:100%;height:100%;display:block}.legend{font-size:11px;display:flex;gap:14px;flex-wrap:wrap;padding:0 17px 12px;color:#a7bcc8}.legend.light{color:var(--sub);padding-top:9px}.dot{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:6px;background:var(--a)}.swatch{display:inline-block;width:15px;height:2px;vertical-align:middle;margin-right:6px;background:var(--a)}.controls{display:flex;gap:13px;align-items:center;flex-wrap:wrap;background:white;border:1px solid var(--line);border-radius:10px;padding:13px 16px;margin:16px 0}.controls input[type=range]{flex:1;min-width:180px;accent-color:var(--blue)}.time{font-variant-numeric:tabular-nums;font-size:13px;min-width:140px}.controls button{min-width:60px}.caption{padding:0 17px 14px;color:var(--sub);font-size:12px}.readouts{display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:12px 17px;border-top:1px solid var(--line)}.readouts b{font-weight:600;font-variant-numeric:tabular-nums}.energy{margin-top:16px}.audit{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:18px}.audit section{background:white;border:1px solid var(--line);border-radius:10px;padding:20px}.audit h2{font-size:15px;margin:0 0 12px}.audit p{font-size:13px;color:var(--sub);margin-bottom:12px}.formula{font-family:"Cambria Math",Georgia,serif;background:#f3f6f5;padding:12px;border-radius:6px;color:var(--ink);font-size:15px;margin-bottom:12px}table{width:100%;border-collapse:collapse;font-size:12px}td{padding:7px 0;border-bottom:1px solid #edf1f1}td:last-child{text-align:right;font-variant-numeric:tabular-nums}footer{font-size:11px;color:var(--sub);margin-top:24px}.muted{color:var(--sub)}code{font-size:11px;color:#3c686e}.warning{color:#8a541f}@media(max-width:850px){main{padding:24px 14px}.top{display:block}.tag{display:inline-block;margin-top:14px}h1{font-size:30px}.cards{grid-template-columns:repeat(2,1fr)}.layout,.audit{grid-template-columns:1fr}.canvaswrap{height:350px}.controls{gap:8px}.time{min-width:120px}}@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto}}
</style></head><body><main>
<header class="top"><div><div class="eyebrow">PerTDE · DYNAMICAL TIDES</div><h1>双星轨道与潮汐反作用</h1><p class="intro">从同一个轨道–模态 Hamiltonian 同时演化两颗恒星。动画、能量交换与守恒量均来自已保存的数值解。</p></div><div class="tag">离线报告 · 可复现数据</div></header>
<nav class="tabs"><button class="active" data-case="binary">01　束缚双星</button><button data-case="capture">02　潮汐近遇</button></nav>
<div class="note" id="scenarioNote"></div><div class="cards" id="cards"></div>
<div class="layout"><section class="panel dark"><div class="head"><span>质心系轨道</span><label><input type="checkbox" id="zoom"> 近心点视野</label></div><div class="canvaswrap"><canvas id="orbit" aria-label="两颗恒星的真实数值轨道"></canvas></div><div class="legend"><span><i class="dot"></i>恒星 1</span><span><i class="dot" style="background:var(--b)"></i>恒星 2</span><span><i class="swatch" style="background:#7c8d98"></i>点质量对照</span><span>长度单位：R<sub>★1</sub></span></div></section>
<section class="panel"><div class="head"><span>表面位移</span><span class="detail">真实幅度</span></div><div class="canvaswrap small"><canvas id="surface" aria-label="本征函数重建的恒星表面位移"></canvas></div><p class="caption">每颗星随质心平移后单独显示。实线为轨道平面的表面物质截线，虚线为未扰动球面。两星使用同一长度比例，位移与星半径之比保持真实值。</p><div class="readouts"><div><div class="k">中心间距 / R<sub>★1</sub></div><b id="separation"></b></div><div><div class="k">E<sub>orb</sub> / E<sub>★</sub></div><b id="currentE"></b></div></div></section></div>
<div class="controls"><button id="play">播放</button><button id="peri">近心点</button><input aria-label="模拟时间" type="range" id="timeline" min="0" max="10000" value="0"><span class="time" id="time"></span><select id="speed" aria-label="播放速度"><option value="0.3">0.3×</option><option value="1" selected>1×</option><option value="3">3×</option></select></div>
<section class="panel energy"><div class="head"><span id="energyTitle">能量交换</span><span class="detail">点击图形可定位时间</span></div><div class="canvaswrap small"><canvas id="energy" aria-label="轨道与模态能量随时间变化"></canvas></div><div class="legend light"><span><i class="swatch" style="background:#168eaa"></i><span id="orbLegend">ΔE<sub>orb</sub></span></span><span><i class="swatch" style="background:#db8f3c"></i><span id="modeLegend">ΔE<sub>modes</sub></span></span><span><i class="swatch" style="background:#9777b9"></i><span id="intLegend">ΔE<sub>int</sub></span></span><span><i class="swatch" style="background:#819097"></i>点质量轨道</span></div><p class="caption" id="energyCaption"></p></section>
<div class="audit"><section><h2>守恒量与数值检查</h2><p>潮汐作用把能量与角动量在轨道和振荡模态之间转移。总能量包含相互作用能，总角动量包含模态角动量。</p><div class="formula">H = E<sub>orb</sub> + E<sub>modes</sub> + E<sub>int</sub>　　J = L<sub>orb</sub> + J<sub>modes</sub></div><table id="checks"></table></section><section><h2>模型与显示范围</h2><p id="model"></p><p>Newtonian 引力、非自转球对称背景、线性 l = 2 振荡模态与双向轨道反作用。未加入阻尼、引力波、质量交换及 quadrupole–quadrupole 势。</p><p id="scope"></p><p>轨迹按物理时间等速播放，完整播放约 40 秒。时间滑块显示最近保存帧，表面由该帧的模态坐标重建。细线预览已完成模拟的轨迹范围，没有延伸至未来轨道。</p></section></div>
<footer><span id="provenance"></span>　生成命令：<code>python make_report.py</code></footer>
</main><script id="simulation-data" type="application/json">__DATA__</script>
<script>
'use strict';
const DATA=JSON.parse(document.getElementById('simulation-data').textContent);
const $=id=>document.getElementById(id), C={a:'#49c4dd',b:'#ffb86b',orb:'#168eaa',modes:'#db8f3c',int:'#9777b9',pm:'#819097'};
let key='binary', d=DATA[key], fraction=0, frame=0, playing=false, last=null;
const fmt=(v,n=3)=>Number(v).toFixed(n), sci=(v,n=3)=>Number(v).toExponential(n).replace('e+','e');
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const basis=DATA.basis;
function nearestFrame(hours,time){let lo=0,hi=hours.length-1;while(lo<hi){const mid=Math.floor((lo+hi)/2);if(hours[mid]<time)lo=mid+1;else hi=mid;}return lo>0&&time-hours[lo-1]<=hours[lo]-time?lo-1:lo;}
function surfaceBounds(){return d.meta.radii_rsun.map((r,a)=>r/d.meta.radii_rsun[0]*(1+(d.meta.max_surface_displacement_bound?.[a]||0)));}
function mat(c){return [0,1,2].map(i=>[0,1,2].map(j=>c.reduce((s,x,a)=>s+x*basis[a][i][j],0)));}
function dot(a,b){return a.reduce((s,x,i)=>s+x*b[i],0);}
function mul(a,n){return a.map(row=>dot(row,n));}
function surfacePoints(star,index){
  const A=mat(d.radial[index][star]), B=mat(d.horizontal[index][star]);
  const ratio=d.meta.radii_rsun[star]/d.meta.radii_rsun[0], points=[];
  for(let j=0;j<=128;j++){
    const theta=2*Math.PI*j/128, n=[Math.cos(theta),Math.sin(theta),0];
    const an=mul(A,n),bn=mul(B,n),a=dot(n,an),b=dot(n,bn);
    points.push(n.map((v,k)=>ratio*((1+a)*v+2*(bn[k]-b*v))));
  }return points;
}
function context(id){const canvas=$(id),rect=canvas.getBoundingClientRect(),ratio=Math.min(window.devicePixelRatio||1,2);canvas.width=Math.round(rect.width*ratio);canvas.height=Math.round(rect.height*ratio);const ctx=canvas.getContext('2d');ctx.scale(ratio,ratio);return {canvas,ctx,w:rect.width,h:rect.height};}
function path(ctx,pts,project,color,width=1,dash=[]){if(!pts.length)return;ctx.beginPath();pts.forEach((v,i)=>{const p=project(v);if(i)ctx.lineTo(p[0],p[1]);else ctx.moveTo(p[0],p[1]);});ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([]);}
function label(ctx,text,x,y,color='#a7bcc8',align='left'){ctx.fillStyle=color;ctx.font='11px system-ui,sans-serif';ctx.textAlign=align;ctx.fillText(text,x,y);}
function nice(v){const a=10**Math.floor(Math.log10(v));return (v/a<2?1:v/a<5?2:5)*a;}
function drawOrbit(){
 const {ctx,w,h}=context('orbit'),m=d.meta.masses_msun,total=m[0]+m[1],f=[m[1]/total,-m[0]/total];
 const bounds=surfaceBounds(), tracks=d.pointMass?d.r.concat(d.pointMass.r):d.r;
 const extent=$('zoom').checked?1.2*Math.max(...f.map((v,a)=>Math.abs(v)*d.meta.viewer_rmin_over_Rstar1+bounds[a])):1.1*Math.max(...tracks.flatMap(v=>f.map((fa,a)=>Math.max(Math.abs(v[0]*fa),Math.abs(v[1]*fa))+bounds[a])));
 const scale=Math.min(w,h)/(2*extent),p=v=>[w/2+v[0]*scale,h/2-v[1]*scale],grid=nice(extent/2.5);
 ctx.fillStyle='#10212d';ctx.fillRect(0,0,w,h);ctx.strokeStyle='#1f3542';ctx.lineWidth=1;
 for(let x=-Math.ceil(extent/grid)*grid;x<=extent;x+=grid){path(ctx,[[x,-extent],[x,extent]],p,'#1d3442');path(ctx,[[-extent,x],[extent,x]],p,'#1d3442');if(Math.abs(x)>grid*.01&&Math.abs(x)<extent*.94){label(ctx,fmt(x,grid<1?1:0),p([x,0])[0]+3,h/2+14);label(ctx,fmt(x,grid<1?1:0),w/2+5,p([0,x])[1]-4);}}
 for(let a=0;a<2;a++){
  const color=a?C.b:C.a;
  if(d.pointMass)path(ctx,d.pointMass.r.map(v=>v.map(x=>x*f[a])),p,'#63727d',.9,[4,5]);
  const traj=d.r.map(v=>v.map(x=>x*f[a]));path(ctx,traj,p,a?'#795532':'#265d73',1);
  path(ctx,traj.slice(0,frame+1),p,color,1.4);
  const center=traj[frame], points=surfacePoints(a,frame).map(v=>v.map((x,k)=>x+center[k]));
  ctx.beginPath();points.forEach((v,i)=>{const z=p(v);i?ctx.lineTo(...z):ctx.moveTo(...z);});ctx.closePath();ctx.fillStyle=color;ctx.globalAlpha=.78;ctx.fill();ctx.globalAlpha=1;ctx.strokeStyle=color;ctx.lineWidth=1.3;ctx.stroke();
 }
 const z=p([0,0]);ctx.fillStyle='#cbd9df';ctx.fillRect(z[0]-2,z[1]-2,4,4);label(ctx,'COM',z[0]+7,z[1]-7);label(ctx,'y / R★1',12,19);label(ctx,'x / R★1',w-12,h-12,'#a7bcc8','right');
 if($('zoom').checked&&f.some((fa,a)=>Math.max(...d.r[frame].slice(0,2).map(v=>Math.abs(v*fa)))-bounds[a]>extent))label(ctx,'恒星位于当前视野之外，请定位至近心点',w/2,32,'#d9e9f0','center');
}
function drawSurface(){const {ctx,w,h}=context('surface');ctx.fillStyle='#fff';ctx.fillRect(0,0,w,h);const largest=Math.max(...surfaceBounds()),size=Math.min(w/(5.4*largest),h/(3.4*largest));for(let a=0;a<2;a++){const cx=w*(a?.74:.26),cy=h*.47,ratio=d.meta.radii_rsun[a]/d.meta.radii_rsun[0],p=v=>[cx+v[0]*size,cy-v[1]*size];ctx.beginPath();ctx.arc(cx,cy,ratio*size,0,2*Math.PI);ctx.strokeStyle='#aebbc0';ctx.setLineDash([4,4]);ctx.lineWidth=1;ctx.stroke();ctx.setLineDash([]);const points=surfacePoints(a,frame);ctx.beginPath();points.forEach((v,i)=>{const z=p(v);i?ctx.lineTo(...z):ctx.moveTo(...z);});ctx.closePath();ctx.fillStyle=a?'#fff0dd':'#def4f8';ctx.fill();path(ctx,points,p,a?'#d49245':'#2a9eb6',2);label(ctx,'恒星 '+(a+1),cx,h-46,'#455d66','center');label(ctx,fmt(d.meta.masses_msun[a],2)+' M☉ · '+fmt(d.meta.radii_rsun[a],3)+' R☉',cx,h-27,'#6c7c83','center');ctx.fillStyle='#6b7e88';ctx.fillRect(cx-1,cy-1,2,2);}label(ctx,'每颗星单独居中 · 长度比例一致',w/2,18,'#6c7c83','center');}
function series(){const bound=key==='binary';return [{v:d.Eorb.map(x=>x-(bound?d.Eorb[0]:0)),c:C.orb},{v:d.Emodes.map(x=>x-(bound?d.Emodes[0]:0)),c:C.modes},{v:d.Eint.map(x=>x-(bound?d.Eint[0]:0)),c:C.int}];}
function drawEnergy(){
 const {ctx,w,h}=context('energy'),left=74,right=20,top=20,bottom=41,ss=series();
 const all=ss.flatMap(s=>s.v),lo=Math.min(0,...all),hi=Math.max(0,...all),pad=.09*(hi-lo||1),ymin=lo-pad,ymax=hi+pad;
 const x=t=>left+t/d.hours.at(-1)*(w-left-right),y=e=>h-bottom-(e-ymin)/(ymax-ymin)*(h-top-bottom);
 ctx.fillStyle='#fff';ctx.fillRect(0,0,w,h);
 for(let j=0;j<=4;j++){const value=ymin+(ymax-ymin)*j/4;path(ctx,[[left,y(value)],[w-right,y(value)]],p=>p,'#e8eeef');label(ctx,sci(value,1),left-8,y(value)+3,'#77868b','right');}
 for(let j=0;j<=5;j++){const t=d.hours.at(-1)*j/5;label(ctx,fmt(t,1),x(t),h-20,'#77868b','center');}
 path(ctx,[[left,y(0)],[w-right,y(0)]],p=>p,'#b6c3c7',1,[3,4]);
 ctx.save();ctx.beginPath();ctx.rect(left,top,w-left-right,h-top-bottom);ctx.clip();
 if(d.pointMass){const start=key==='binary'?d.pointMass.Eorb[0]:0;path(ctx,d.pointMass.hours.map((t,i)=>[x(t),y(d.pointMass.Eorb[i]-start)]),p=>p,C.pm,1.1,[4,4]);}
 for(const s of ss)path(ctx,s.v.map((v,i)=>[x(d.hours[i]),y(v)]),p=>p,s.c,1.3);
 path(ctx,[[x(d.hours[frame]),top],[x(d.hours[frame]),h-bottom]],p=>p,'#334d5d',1);
 for(const s of ss){ctx.beginPath();ctx.arc(x(d.hours[frame]),y(s.v[frame]),3,0,2*Math.PI);ctx.fillStyle=s.c;ctx.fill();}
 ctx.restore();
 label(ctx,'t / hour',w-right,h-4,'#77868b','right');label(ctx,'E / E★',left,12,'#77868b');
 $('energy').onclick=e=>{const rect=$('energy').getBoundingClientRect();fraction=Math.max(0,Math.min(1,(e.clientX-rect.left-left)/(w-left-right)));draw();};
}
function draw(){fraction=Math.max(0,Math.min(1,fraction));frame=nearestFrame(d.hours,fraction*d.hours.at(-1));$('timeline').value=Math.round(fraction*10000);$('time').textContent=fmt(d.hours[frame],2)+' / '+fmt(d.hours.at(-1),2)+' h';$('separation').textContent=fmt(d.separation[frame],4);$('currentE').textContent=sci(d.Eorb[frame],4);drawOrbit();drawSurface();drawEnergy();}
function card(k,v,s){return '<div class="card"><div class="k">'+k+'</div><div class="v">'+v+'</div><div class="detail">'+s+'</div></div>';}
function select(which){
 key=which;d=DATA[key];fraction=0;playing=false;$('play').textContent='播放';$('zoom').checked=false;const m=d.meta,bound=key==='binary';
 document.querySelectorAll('[data-case]').forEach(el=>el.classList.toggle('active',el.dataset.case===key));
 const captured=m.first_pass_capture===true,hasPericenter=m.viewer_pericenter_hours.length>0,hasPeriod=Number.isFinite(m.inferred_Kepler_return_period_days)&&m.inferred_Kepler_return_period_days>0;
 const stop=m.termination==='outbound_radius'?'到达出射参考距离':m.termination==='contact'?'达到球面接触终止条件':'达到积分时间上限';
 const returnNote=captured&&hasPeriod?'由出射轨道要素推断的 '+fmt(m.inferred_Kepler_return_period_days,1)+' 天 Kepler 周期<strong>未被积分模拟</strong>。':'';
 $('scenarioNote').innerHTML=bound?'已积分 '+fmt(m.duration_seconds/m.Kepler_period_seconds,3)+' 个初始 Kepler 周期。初始 a = '+fmt(m.initial_a_over_Rstar1,1)+' R★1，e = '+fmt(m.initial_osculating_e,2)+'。'+(m.orbital_energy_always_negative?'保存时刻的轨道能始终为负。':'保存时刻的轨道能未始终保持为负。'):(captured?'首次近遇后满足本模型的<strong>首次潮汐俘获</strong>判据。':'本次运行<strong>未确认首次潮汐俘获</strong>。')+'实际积分 '+fmt(m.duration_seconds/86400,3)+' 天，'+stop+'。'+returnNote+(captured?'永久俘获尚未建立。':'判定以出射事件、末态轨道能、相互作用能及守恒误差为依据。');
 const orbitDetail=bound?(Number.isFinite(m.mean_apsidal_advance_degrees)?'平均进动 '+fmt(m.mean_apsidal_advance_degrees,3)+'° / orbit':'近心点事件不足以测量进动'):(captured?'满足首次俘获判据':'未确认首次俘获');
 $('cards').innerHTML=card('实际积分时长',fmt(m.duration_seconds/3600,2)+' h',bound?fmt(m.duration_seconds/m.Kepler_period_seconds,3)+' 个初始轨道周期':stop)+card(hasPericenter?'事件最小中心间距':'采样最小中心间距',fmt(m.viewer_rmin_over_Rstar1,4)+' R★1',hasPericenter?'通过近心点事件求根测量':'未记录近心点事件，取保存时刻最小值')+card('初始 Eorb / E★',sci(m.viewer_E_orb_initial,4),bound?'初始束缚轨道':'v∞ = '+fmt(m.v_infinity_kms,3)+' km/s')+card('末态 Eorb / E★',sci(m.viewer_E_orb_final,4),orbitDetail);
 $('peri').disabled=!hasPericenter;$('peri').title=hasPericenter?'定位至首次近心点的最近保存帧':'本次积分没有近心点事件';
 $('orbLegend').innerHTML=(bound?'Δ':'')+'E<sub>orb</sub>';$('modeLegend').innerHTML=(bound?'Δ':'')+'E<sub>modes</sub>';$('intLegend').innerHTML=(bound?'Δ':'')+'E<sub>int</sub>';
 $('energyTitle').textContent=bound?'相对于初态的能量变化':'首次近遇的能量分配';
 $('energyCaption').textContent=(bound?'各分量均减去初始值。':'显示绝对轨道能、模态能与相互作用能。')+' E★ = G M★1² / R★1 = '+sci(m.viewer_energy_unit_joule,4)+' J。灰色虚线为使用相同初始轨道的点质量对照。';
 $('checks').innerHTML=[['max |H(t) − H(0)| / E★',sci(m.viewer_max_energy_error_over_Estar)],['max |J(t) − J(0)| / |J(0)|',sci(m.viewer_max_angular_momentum_error)],['ODE 相对 / 绝对容差',sci(m.rtol,1)+' / '+sci(m.atol,1)],['保存时刻的最小表面包络间隙 / R☉',fmt(m.minimum_surface_enclosure_gap_rsun,5)],['最大模态能 / 单星束缚能',sci(Math.max(...m.max_mode_binding_fraction))],['保存帧 / 动画帧',m.source_samples+' / '+m.viewer_samples]].map(row=>'<tr><td>'+row[0]+'</td><td>'+row[1]+'</td></tr>').join('');
 $('model').textContent=m.star_names.map((s,i)=>s+'，'+m.mode_orders[i].length+' 个径向阶').join('。')+'。每个 l = 2 模态同时演化五个 STF 分量，所有模态都参与反作用。';
 $('scope').textContent=bound?'初始振荡采用瞬时绝热形变及其时间导数，随后由完整动力学方程演化。当前图形显示有限时长的守恒系统演化。':'模态在有限入射距离处初始化为零。无阻尼模型中的振荡能在后续近遇中可能返回轨道，首次能量俘获不能证明长期存活或最终圆化。';
 $('provenance').textContent='数据：results/'+key+'.npz 与 '+key+'.json。动画坐标保留绘图精度，守恒误差使用完整保存数组计算。';draw();
}
document.querySelectorAll('[data-case]').forEach(el=>el.onclick=()=>select(el.dataset.case));
$('play').onclick=()=>{if(fraction>=1)fraction=0;playing=!playing;last=null;$('play').textContent=playing?'暂停':'播放';};
$('timeline').oninput=e=>{fraction=+e.target.value/10000;draw();};
$('zoom').onchange=draw;
$('peri').onclick=()=>{if(!d.meta.viewer_pericenter_hours.length)return;fraction=d.meta.viewer_pericenter_hours[0]/d.hours.at(-1);draw();};
function tick(stamp){if(playing&&last!==null){fraction=Math.min(1,fraction+(stamp-last)/40000*+$('speed').value);if(fraction>=1){playing=false;$('play').textContent='播放';}draw();}last=stamp;requestAnimationFrame(tick);}
window.addEventListener('resize',draw);select('binary');requestAnimationFrame(tick);
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "report.html")
    parser.add_argument("--maximum-frames", type=int, default=2401)
    args = parser.parse_args()
    if args.maximum_frames < 2:
        parser.error("--maximum-frames must be at least 2")
    data = {
        key: load_case(args.results, key, args.maximum_frames) for key in ("binary", "capture")
    }
    summary = json.loads((args.results / "summary.json").read_text())
    for key in ("binary", "capture"):
        for field in ("star_names", "E_orb_initial", "E_orb_final", "duration_seconds"):
            if data[key]["meta"][field] != summary[key][field]:
                raise ValueError(f"summary.json is inconsistent with {key}.json: {field}")
    data["basis"] = BASIS.tolist()
    encoded = json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("</", "<\\/")
    args.output.write_text(HTML.replace("__DATA__", encoded), encoding="utf-8")
    print(f"Wrote {args.output} ({args.output.stat().st_size/1024**2:.2f} MiB)")


if __name__ == "__main__":
    main()
