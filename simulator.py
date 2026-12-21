"""Didactic, synthetic model of a potentiometric electrode array.
All selectivity, offset, dynamic and matrix coefficients are illustrative.
Concentrations approximate activities; this is NOT a speciation model.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

IONS = ["NH₄⁺", "K⁺", "Ca²⁺", "Mg²⁺", "NO₃⁻", "Cl⁻"]
KEYS = ["NH4", "K", "Ca", "Mg", "NO3", "Cl"]
FEATURES = [f"E_{k}_mV" for k in KEYS] + ["pH", "EC_uS_cm", "T_C"]
TARGETS = [f"c_{k}_mmol_L" for k in KEYS]
MOLAR_MASS = np.array([18.039,39.098,40.078,24.305,62.005,35.45])
COLORS = ["#73a18a","#47836c","#7996bd","#4d78a3","#c1a06b","#9e8053"]
Z = np.array([1,1,2,2,-1,-1])
PAIR = np.array([1,0,3,2,5,4])
K = np.array([.20,.08,.10,.35,.07,.005])
E0 = np.array([205.,190.,115.,130.,-180.,-195.])
MATRIX_OFFSET = np.array([1.1,-.8,1.5,-1.2,.7,-.5])
CAL_LEVELS = np.array([.02,.05,.15,.5,1.5,5.])
WATER = np.array([.025,.15,.25,.12,.08,.2])
RIVER = np.array([.18,1.4,1.6,.65,.8,2.4])
IDEAL_MASK = np.ones(6, dtype=bool)

def nernst_slope(temperature):
    """mV per concentration decade, with ionic charge sign."""
    return 59.159 * (temperature + 273.15) / 298.15 / Z

def potential(c, temperature=25, interference=True):
    """Simplified Nikolsky–Eisenman response; pairs have equal absolute charge."""
    c = np.asarray(c, dtype=float)
    effective = c + K * c[PAIR] if interference else c
    return E0 + nernst_slope(temperature) * np.log10(np.maximum(effective, 1e-6) / 1000)

def conductivity(c, temperature):
    """Illustrative conductivity proxy. Na+ and sulfate balance ionic charges."""
    c = np.asarray(c)
    positive = c[0] + c[1] + 2*c[2] + 2*c[3]
    negative = c[4] + c[5]
    na = max(0, negative-positive) + .1
    sulfate = max(0, positive-negative)/2 + .05
    return float((c @ np.array([73.5,73.5,119,106,71.5,76.3]) + 50.1*na + 160*sulfate)
                 * (1+.02*(temperature-25)))

def channel_offset(mask):
    """Optional hypothetical electronic coupling, NOT an ISE interference law."""
    return np.array([sum((-.68 if (i+j)%2 else .82)
                         for j in range(6) if j != i and mask[j]) for i in range(6)])

def response_tau(c, matrix):
    return np.clip((8+2*np.arange(6)+10/np.sqrt(np.maximum(.02,c)))
                   * (1.5 if matrix == "river" else 1),8,115)

def equilibrium(c, temperature, matrix, mask, interference, coupling):
    return (potential(c,temperature,interference)
            + (MATRIX_OFFSET if matrix=="river" else 0)
            + (channel_offset(mask) if coupling else 0))

def is_stable(traces, mask):
    if len(traces) < 21 or not np.any(mask):
        return False
    tail = traces[-20:,mask]
    return bool(np.all(np.abs(tail[:10].mean(0)-tail[10:].mean(0)) <= .5)
                and np.all(tail.std(0,ddof=1) <= 1.2))

@dataclass
class Measurement:
    x: np.ndarray
    trace: pd.DataFrame
    stable: bool
    elapsed: int
    t90: np.ndarray

def simulate(c, temperature=25, ph=7.2, matrix="lab", mask=None, noise=.3,
             duration="auto", interference=True, coupling=False, rng=None):
    """Simulate a 1 Hz transient; auto stop after stable 20 s window, 60–300 s."""
    rng = rng if rng is not None else np.random.default_rng()
    c = np.asarray(c, dtype=float)
    mask = IDEAL_MASK.copy() if mask is None else np.asarray(mask,dtype=bool)
    t = np.arange((300 if duration=="auto" else int(duration))+1)
    eq = equilibrium(c,temperature,matrix,mask,interference,coupling)
    tau = response_tau(c,matrix)
    trace = eq + np.array([-32,34,-32,34,-32,34])*np.exp(-t[:,None]/tau)
    trace += rng.normal(0, noise, trace.shape)
    trace[:,~mask] = np.nan
    if duration=="auto":
        for end in range(60,301,5):
            if is_stable(trace[:end+1],mask):
                trace=trace[:end+1];break
    x = np.full(9,np.nan)
    x[:6][mask] = trace[-20:,mask].mean(0)
    x[6] = ph + rng.normal(0,.015)
    x[7] = conductivity(c,temperature)*(1+rng.normal(0,.01))
    x[8] = temperature + rng.normal(0,.04)
    return Measurement(x,pd.DataFrame(trace,columns=FEATURES[:6]).rename_axis("time_s").reset_index(),
                       is_stable(trace,mask),len(trace)-1,np.where(mask,np.log(10)*tau,np.nan))

def insertion(c, temperature, ph, matrix, old_mask, new_mask, noise, duration,
              interference, coupling, rng=None):
    """Separate an electrode insertion event from analyte cross-sensitivity."""
    rng = rng if rng is not None else np.random.default_rng()
    old_mask, new_mask = np.asarray(old_mask,dtype=bool),np.asarray(new_mask,dtype=bool)
    old = equilibrium(c,temperature,matrix,old_mask,interference,coupling)
    new = equilibrium(c,temperature,matrix,new_mask,interference,coupling)
    start = np.where(old_mask,old,new+np.array([-32,34,-32,34,-32,34]))
    t = np.arange((300 if duration=="auto" else int(duration))+1)
    tau = response_tau(c,matrix)
    post = new + (start-new)*np.exp(-t[:,None]/tau)
    if coupling:
        n = np.count_nonzero(old_mask!=new_mask)
        post += (old_mask & new_mask)*np.array([2.8,-2.8,2.8,-2.8,2.8,-2.8])*n*np.exp(-t[:,None]/8)
    post += rng.normal(0,noise,post.shape)
    post[:,~new_mask]=np.nan
    if duration=="auto":
        for end in range(60,301,5):
            if is_stable(post[:end+1],new_mask):
                post=post[:end+1];break
    before=np.tile(old,(10,1))+rng.normal(0,noise,(10,6));before[:,~old_mask]=np.nan
    trace=pd.DataFrame(np.vstack([before,post]),columns=FEATURES[:6]).rename_axis("time_s").reset_index()
    deltas=pd.DataFrame({"Jon":IONS,"Przed [mV]":np.where(old_mask,before.mean(0),np.nan),
                        "Po [mV]":np.where(new_mask,post[-20:].mean(0),np.nan)})
    deltas["ΔE [mV]"]=deltas["Po [mV]"]-deltas["Przed [mV]"]
    return trace, deltas

def calibrate(index, noise=.3, duration="auto", rng=None):
    rng = rng if rng is not None else np.random.default_rng()
    mask=np.arange(6)==index
    rows=[]
    for level in CAL_LEVELS:
        c=np.zeros(6);c[index]=level
        m=simulate(c,mask=mask,noise=noise,duration=duration,interference=False,rng=rng)
        rows.append({"concentration_mmol_L":level,"E_mV":m.x[index],"time_s":m.elapsed,"stable":m.stable})
    df=pd.DataFrame(rows)
    x=np.log10(df.concentration_mmol_L.to_numpy()/1000)
    y=df.E_mV.to_numpy()
    slope,intercept=np.polyfit(x,y,1)
    r2=1-((y-(slope*x+intercept))**2).sum()/((y-y.mean())**2).sum()
    return {"slope":slope,"intercept":intercept,"r2":r2,"points":df}

def estimate(index, electrode_potential, temperature=25, calibration=None):
    if calibration:
        slope=calibration["slope"]*(temperature+273.15)/298.15
        intercept=calibration["intercept"]
    else:
        slope=nernst_slope(temperature)[index];intercept=E0[index]
    return float(1000*10**np.clip((electrode_potential-intercept)/slope,-10,1))

def composition(matrix,rng):
    ranges=np.array([[.025,.65],[.15,2],[.5,3],[.2,2],[.12,2],[.5,5]]) if matrix=="river" else np.array([[.025,4],[.05,5],[.05,4],[.05,4],[.05,5],[.1,6]])
    return np.exp(rng.uniform(np.log(ranges[:,0]),np.log(ranges[:,1])))

def record(sample_id, experiment, matrix, c, measurement, rep=1):
    return {"sample_id":sample_id,"experiment":experiment,"matrix":matrix,"replicate":rep,
            "stable":measurement.stable,"duration_s":measurement.elapsed,
            **dict(zip(FEATURES,measurement.x)),**dict(zip(TARGETS,c)),
            **{f"t90_{k}_s":v for k,v in zip(KEYS,measurement.t90)}}

def campaign(n,reps,matrix,experiment,noise,duration,interference,coupling,rng):
    rows=[]
    for i in range(n):
        c=composition(matrix,rng)
        t=rng.uniform(12,23) if matrix=="river" else rng.uniform(20,27)
        ph=rng.uniform(6.7,8.2)
        for rep in range(1,reps+1):
            m=simulate(c,t,ph,matrix,noise=noise,duration=duration,interference=interference,coupling=coupling,rng=rng)
            rows.append(record(f"{experiment}-{i+1:04d}",experiment,matrix,c,m,rep))
    return rows

def integrate(records):
    """Aggregate repeated readings before splitting independent sample IDs."""
    df=pd.DataFrame(records)
    if df.empty:return df
    df=df[~df.matrix.isin(["cal","pre"])]
    if df.empty:return df
    numeric=FEATURES+TARGETS+["duration_s"]+[f"t90_{k}_s" for k in KEYS]
    aggregates={**{k:"mean" for k in numeric},"matrix":"first","experiment":"first","stable":"all","replicate":"count"}
    return df.groupby("sample_id",as_index=False).agg(aggregates).rename(columns={"replicate":"n_repeats"})
