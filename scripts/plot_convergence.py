#!/usr/bin/env python3
"""
plot_convergence.py -- measure how the Bondi error shrinks with resolution.

Usage (in the folder where run_convergence.sh was run):
    python plot_convergence.py 16 24 32 48 64

For each resolution N it compares the final dump with the analytic Bondi
solution (and with the initial dump, which is what KHARMA's own test does)
and fits error ~ N^p. A second-order scheme should give p close to -2.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_bondi import bondi_analytic, deck_value, read_dump

RES = [int(x) for x in sys.argv[1:]] or [16, 24, 32, 48, 64]

err_vs_start, err_vs_analytic = [], []
for N in RES:
    r0, rho0, _, _, deck = read_dump(f"run_{N}/bondi.out0.00000.phdf")
    r1, rho1, _, _, _ = read_dump(f"run_{N}/bondi.out0.final.phdf")
    rs = float(deck_value(deck, "bondi", "rs", 8.0))
    mdot = float(deck_value(deck, "bondi", "mdot", 1.0))
    gam = float(deck_value(deck, "GRMHD", "gamma", 5.0 / 3.0))
    rho_a, _, _ = bondi_analytic(r1, rs, mdot, gam)
    err_vs_start.append(np.mean(np.abs(rho1 - rho0)))
    err_vs_analytic.append(np.mean(np.abs(rho1 - rho_a)))

err_vs_start = np.array(err_vs_start)
err_vs_analytic = np.array(err_vs_analytic)
p_start = np.polyfit(np.log(RES), np.log(err_vs_start), 1)[0]
p_anal = np.polyfit(np.log(RES), np.log(err_vs_analytic), 1)[0]

print(" N    L1(final - initial)   L1(final - analytic)")
for N, a, b in zip(RES, err_vs_start, err_vs_analytic):
    print(f"{N:3d}   {a:.4e}            {b:.4e}")
print(f"slope vs initial  = {p_start:.2f}")
print(f"slope vs analytic = {p_anal:.2f}")
print("KHARMA's own test passes if the slope is between -2.3 and -1.85")

fig, ax = plt.subplots(figsize=(5, 4))
ax.loglog(RES, err_vs_start, "s-", label=f"final vs initial (slope {p_start:.2f})")
ax.loglog(RES, err_vs_analytic, "o--", label=f"final vs analytic (slope {p_anal:.2f})")
N = np.array([RES[0], RES[-1]], dtype=float)
ax.loglog(N, err_vs_start[0] * (N / RES[0]) ** -2, "k:", label=r"$N^{-2}$")
ax.set_xlabel("N (zones per direction)")
ax.set_ylabel(r"L1 error in $\rho$")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("bondi_convergence.png", dpi=150)
print("wrote bondi_convergence.png")
