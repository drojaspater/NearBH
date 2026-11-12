#!/usr/bin/env python3
"""
plot_bondi.py -- first look at KHARMA Bondi dumps.

Usage:
    python plot_bondi.py dumps_kharma

Reads the first and final dump (bondi.out0.*.phdf), averages over theta,
and plots rho(r) and u(r) against the analytic Bondi (Michel) solution,
computed with the same formulas KHARMA uses in kharma/prob/bondi.hpp.
"""
import glob
import os
import sys

import h5py
import matplotlib
matplotlib.use("Agg")          # write PNG files, no window needed
import matplotlib.pyplot as plt
import numpy as np



# 1. Analytic solution (port of get_T / get_bondi_soln in bondi.hpp)

def _tfunc(T, r, C1, C2, n):
    A = 1.0 + (1.0 + n) * T
    B = C1 / (r * r * T**n)
    return A * A * (1.0 - 2.0 / r + B * B) - C2


def _get_T(r, C1, C2, n, rs):
    Tinf = (np.sqrt(C2) - 1.0) / (n + 1.0)
    Tnear = (C1 * np.sqrt(2.0 / r**3)) ** (1.0 / n)
    Tmin = Tinf if r < rs else max(Tnear, Tinf)
    Tmax = Tnear if r < rs else 1.0
    T0, T1 = Tmin, Tmax
    f0 = _tfunc(T0, r, C1, C2, n)
    for _ in range(200):                      # bisection, as in KHARMA
        Th = 0.5 * (T0 + T1)
        fh = _tfunc(Th, r, C1, C2, n)
        if fh * f0 > 0:
            T0, f0 = Th, fh
        else:
            T1 = Th
    return 0.5 * (T0 + T1)


def bondi_analytic(r, rs, mdot, gam):
    """Return rho, u (internal energy density), u^r (Boyer-Lindquist)."""
    n = 1.0 / (gam - 1.0)
    uc = np.sqrt(1.0 / (2.0 * rs))
    Vc = np.sqrt(uc * uc / (1.0 - 3.0 * uc * uc))
    Tc = -n * Vc * Vc / ((n + 1.0) * (n * Vc * Vc - 1.0))
    C1 = uc * rs * rs * Tc**n
    A = 1.0 + (1.0 + n) * Tc
    C2 = A * A * (1.0 - 2.0 / rs + uc * uc)
    K = (4.0 * np.pi * C1 / mdot) ** (1.0 / n)
    T = np.array([_get_T(ri, C1, C2, n, rs) for ri in np.atleast_1d(r)])
    rho = T**n / K**n
    u = rho * T * n
    ur = -C1 / (T**n * r * r)
    return rho, u, ur



# 2. Reading a Parthenon/KHARMA dump with plain h5py
def read_dump(fname):
    """Return r (1D), theta-averaged rho(r), u(r), the time, and the input deck text."""
    with h5py.File(fname, "r") as f:
        t = float(f["Info"].attrs["Time"])
        # x1 is the "native" radial coordinate; for MKS/EKS, r = exp(x1)
        x1 = f["VolumeLocations/x"][()]          # shape (nblocks, nx1)
        rho = f["prims.rho"][()]                 # shape (nblocks, nx3, nx2, nx1)
        u = f["prims.u"][()]
        deck = f["Input"].attrs["File"]
        deck = deck.decode() if isinstance(deck, bytes) else str(deck)
    r_blocks = np.exp(x1)
    # Blocks are pieces of the grid; gather all (r, value) pairs, then average
    # every radius over the theta direction and over blocks sharing that radius.
    r_all = np.repeat(r_blocks[:, None, None, :], rho.shape[1], axis=1)
    r_all = np.repeat(r_all, rho.shape[2], axis=2).ravel()
    rr = np.round(r_all, 10)
    r_unique = np.unique(rr)
    rho_r = np.array([rho.ravel()[rr == ri].mean() for ri in r_unique])
    u_r = np.array([u.ravel()[rr == ri].mean() for ri in r_unique])
    return r_unique, rho_r, u_r, t, deck


def deck_value(deck, block, key, default):
    """Very small parser for 'key = value' lines inside <block> of the deck."""
    inside = False
    for line in deck.splitlines():
        line = line.split("#")[0].strip()
        if line.startswith("<"):
            inside = (line == f"<{block}>")
            continue
        if inside and "=" in line:
            k, v = [s.strip() for s in line.split("=", 1)]
            if k == key:
                return v
    return default



# 3. Main: compare first and last dump with the analytic solution
def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "dumps_kharma"
    files = sorted(glob.glob(os.path.join(folder, "*.out0.*.phdf")))
    if not files:
        sys.exit(f"No dumps found in {folder}")
    first, last = files[0], files[-1]       # 'final' sorts after the numbers
    print("first dump:", first)
    print("last dump: ", last)

    r0, rho0, u0, t0, deck = read_dump(first)
    r1, rho1, u1, t1, _ = read_dump(last)

    rs = float(deck_value(deck, "bondi", "rs", 8.0))
    mdot = float(deck_value(deck, "bondi", "mdot", 1.0))
    gam = float(deck_value(deck, "GRMHD", "gamma", 5.0 / 3.0))
    print(f"rs = {rs}, mdot = {mdot}, gamma = {gam}")

    rho_a, u_a, _ = bondi_analytic(r1, rs, mdot, gam)
    # Error outside the horizon region (as KHARMA's own test does)
    mask = r1 > 3.0
    err = np.mean(np.abs(rho1[mask] - rho_a[mask]))
    print(f"t = {t1:.1f}: L1 error in rho vs analytic (r > 3) = {err:.3e}")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].loglog(r1, rho_a, "k-", lw=3, alpha=0.3, label="analytic")
    ax[0].loglog(r0, rho0, "b--", label=f"t = {t0:.0f}")
    ax[0].loglog(r1, rho1, "r:", label=f"t = {t1:.0f}")
    ax[0].set_xlabel(r"$r\;[r_g]$"); ax[0].set_ylabel(r"$\rho$ (code units)")
    ax[0].legend()
    ax[1].loglog(r1, u_a, "k-", lw=3, alpha=0.3, label="analytic")
    ax[1].loglog(r0, u0, "b--", label=f"t = {t0:.0f}")
    ax[1].loglog(r1, u1, "r:", label=f"t = {t1:.0f}")
    ax[1].set_xlabel(r"$r\;[r_g]$"); ax[1].set_ylabel(r"$u$ (code units)")
    ax[1].legend()
    fig.suptitle("KHARMA Bondi test: theta-averaged profiles")
    fig.tight_layout()
    fig.savefig("bondi_profiles.png", dpi=150)
    print("wrote bondi_profiles.png")

    # History file: one line of global quantities every output1/dt
    hst = glob.glob(os.path.join(folder, "*.hst"))
    if hst:
        data = np.loadtxt(hst[0])
        with open(hst[0]) as f:
            header = [l for l in f if l.startswith("# [")][-1]
        # header looks like "# [1]=time  [2]=dt ..." -> list of column names
        names = [tok.split("=")[1] for tok in header[1:].split() if "=" in tok]
        print("history columns:", ", ".join(names))
        col = "Mass" if "Mass" in names else "PFlags"
        fig, axh = plt.subplots(figsize=(5, 4))
        axh.plot(data[:, 0], data[:, names.index(col)])
        axh.set_xlabel("t"); axh.set_ylabel(col)
        fig.tight_layout(); fig.savefig("bondi_history.png", dpi=150)
        print(f"wrote bondi_history.png (plots '{col}' vs time)")


if __name__ == "__main__":
    main()
