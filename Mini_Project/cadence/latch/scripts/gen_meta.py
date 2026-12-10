"""Spectre reference for the SAR metastability application (PROJECT_PLAN.md section 7), same circuit, meter and
checks as the dataset (gen_dataset.py).

  floor    how small an input Spectre resolves: nominal condition, dvin = +-1 uV ... +-1 fV (one per decade), at the
           dataset tolerances and at much tighter ones. A correct decision sign and a delay on the log-law line mean
           the input is still resolved.
  floor_tol, floor_diag  tighter tolerances (reltol 1e-7 / 1e-8, or vabstol 1e-15) do not converge; a 4x smaller max
           step moves t_d toward the log law by 0.2-0.5 ps at 10 pV - 100 fV
  curves   t_d(dvin) curves for the rate calculation: VCM = VDD/2, VDD 0.9 / 1.0 / 1.1 V x T 0 / 27 / 85 C, dvin from
           DV_MIN to VDD (the largest residue for a 2*VDD differential full scale), 6 points per decade, max step 0.25 ps
  collect  meter output -> data/meta/<run>.csv (dataset columns, plus the run's tolerance tag)

Usage: floor | floor_tol | floor_diag | curves | collect"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sa_sim import LATCH, run, TOL
from gen_dataset import base, read_meter, metrics, HEADER

OUT = os.path.join(LATCH, "data", "meta")
TOLS = {"std": TOL, "mid": "reltol=1e-7 vabstol=1e-14 iabstol=1e-15", "tight": "reltol=1e-8 vabstol=1e-16 iabstol=1e-17",
        "abs": "reltol=1e-6 vabstol=1e-15 iabstol=1e-16"}  # mid and tight do not converge (floor_tol)
TRAN = "tran stop=2n maxstep=1p errpreset=conservative outputstart=1.99n"
TRAN_TIGHT = "tran stop=2n maxstep=0.5p errpreset=conservative outputstart=1.99n"
TRAN_FINE = TRAN.replace("maxstep=1p", "maxstep=0.25p")  # floor_diag: moves t_d by up to 0.3 ps at 1-100 pV
DV_MIN = 1e-14  # floor: the decision sign is wrong at 1 fV
CONDITIONS = [(vdd / 2, vdd, t) for vdd in (0.9, 1.0, 1.1) for t in (0, 27, 85)]


def simulate(name, pts, tol="std", tran=None):
    rows = "\n".join(f"{i} " + " ".join(f"{v:.10g}" for v in p) for i, p in enumerate(pts))
    body = "\n".join([
        f'MTR (clk outp outn vsup vdd) sa_meter vdd=vdd pid=pid dvin=dvin vcm=vcm file="raw/{name}/meter.txt"',
        f"simOpts options {TOLS[tol]} temp=27 tnom=27 save=none",
        f"pts paramset {{\npid dvin vcm vdd temp\n{rows}\n}}",
        "sw sweep paramset=pts {", f"  tr {tran or (TRAN if tol == 'std' else TRAN_TIGHT)}", "}"])
    np.savetxt(os.path.join(OUT, f"points_{name}.csv"), pts, delimiter=",", fmt="%.10g",
               header="dvin_V,vcm_V,vdd_V,temp_C", comments="")
    try:
        run(name, body, base=base())
    except RuntimeError as e:
        print(e)


def collect(name):
    pts = np.loadtxt(os.path.join(OUT, f"points_{name}.csv"), delimiter=",", skiprows=1, ndmin=2)
    m = read_meter(name)
    out = np.array([[*p, *(metrics(p, m[i]) if i in m else [np.nan, np.nan, 0, np.nan, 0])] for i, p in enumerate(pts)])
    np.savetxt(os.path.join(OUT, f"{name}.csv"), out, delimiter=",", header=HEADER, comments="",
               fmt=["%.10g"] * 4 + ["%.6f", "%.5f", "%d", "%.5f", "%d"])
    print(f"{name}: {len(out)} points, {len(m)} measured, {int(out[:, 8].sum())} ok")
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "floor":
        dvs = 10.0 ** -np.arange(6, 16)
        pts = np.array([(s * dv, 0.5, 1.0, 27) for dv in dvs for s in (1, -1)])
        simulate("meta_floor", pts)
    elif cmd == "floor_tol":  # the small inputs again at tighter tolerances (reltol 1e-9 does not start)
        dvs = 10.0 ** -np.arange(9, 16)
        pts = np.array([(s * dv, 0.5, 1.0, 27) for dv in dvs for s in (1, -1)])
        simulate("meta_floor_mid", pts, tol="mid")
        simulate("meta_floor_tight", pts, tol="tight")
    elif cmd == "floor_diag":  # one setting changed at a time: absolute tolerances, or a 4x smaller max step
        pts = np.array([(dv, 0.5, 1.0, 27) for dv in 10.0 ** -np.arange(9, 15)])
        simulate("meta_floor_abs", pts, tol="abs", tran=TRAN)
        simulate("meta_floor_step", pts, tran=TRAN.replace("maxstep=1p", "maxstep=0.25p"))
    elif cmd == "curves":
        dvs = 10 ** np.arange(np.log10(DV_MIN), 0.001, 1 / 6)
        pts = np.array([(dv, *c) for c in CONDITIONS for dv in np.append(dvs[dvs < c[1]], c[1])])
        simulate("meta_curves", pts, tran=TRAN_FINE)
    elif cmd == "collect":
        for name in sys.argv[2:] or ("meta_floor", "meta_floor_abs", "meta_floor_step", "meta_curves"):
            if os.path.exists(os.path.join(LATCH, "raw", name, "meter.txt")):
                collect(name)
