"""Waveforms for the report's Fig 1: one comparison from reset at the nominal condition (VCM 0.5 V, VDD 1.0 V,
27 C) for dvin = 100 mV, 1 mV, 1 uV and 1 nV, with the internal nodes saved. Same netlist and tolerances as the
dataset (sa_tb_ade.scs, sa_sim.TOL, 0.25 ps max step as in gen_meta.py curves). Writes data/fig1_waves.npz.
Usage: run | collect"""
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sa_sim import LATCH, run, TOL
from cf import read_psf

NAME = "fig1_waves"
DVS = [1e-1, 1e-3, 1e-6, 1e-9]
SIGNALS = ["clk", "outp", "outn", "I_SA.X", "I_SA.Y", "I_SA.P", "I_SA.Q"]

if __name__ == "__main__":
    if sys.argv[1] == "run":
        rows = "\n".join(f"{dv:.10g} 0.5 1.0 27" for dv in DVS)
        run(NAME, "\n".join([
            f"simOpts options {TOL} temp=27 tnom=27 save=selected",
            "save " + " ".join(SIGNALS),
            f"pts paramset {{\ndvin vcm vdd temp\n{rows}\n}}",
            "sw sweep paramset=pts {", "  tr tran stop=1.6n maxstep=0.25p errpreset=conservative", "}"]))
    files = {int(re.search(r"sw-(\d+)", os.path.basename(f)).group(1)): f
             for f in glob.glob(os.path.join(LATCH, "raw", NAME, "sw-*_tr.tran.tran"))}
    out = {"dvin": np.array(DVS)}
    for i in sorted(files):
        d = read_psf(files[i])
        out[f"t_{i}"] = d["time"]
        for s in SIGNALS:
            out[f"{s.replace('I_SA.', '').lower()}_{i}"] = d[s]
    np.savez(os.path.join(LATCH, "data", "fig1_waves.npz"), **out)
    print(f"{len(files)} waveforms -> data/fig1_waves.npz; signals {sorted(d)}")
