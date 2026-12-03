#!/usr/bin/env python3
"""Split an igrmonty spectrum (SYNCHROTRON=1, BREMSSTRAHLUNG=2, COMPTON=1) into
synchrotron, bremsstrahlung and inverse-Compton curves, as in Fig. 2 of Nosirov et al. (2026).

igrmonty stores output/nuLnu with shape (8, N_EBINS, N_THBINS):
  type 0..3 : photons born as synchrotron, scattered 0, 1, 2, >=3 times
  type 4..7 : photons born as bremsstrahlung, scattered 0, 1, 2, >=3 times
So: synchrotron = type 0, bremsstrahlung = type 4, Compton = types 1,2,3,5,6,7.

Usage:
  python plot-three-components.py spectrum.h5 --distance-pc 15 --out compton/results
"""
import argparse
from pathlib import Path
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ME, CL, HPL, LSUN, PC = 9.1093826e-28, 2.99792458e10, 6.6260693e-27, 3.827e33, 3.0856775814913673e18

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('spectrum', type=Path)
p.add_argument('--distance-pc', type=float, default=15.)
p.add_argument('--out', type=Path, default=Path('.'))
p.add_argument('--label', default='')
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)

with h5py.File(a.spectrum) as f:
    flags = {k: int(f['params/' + k][()]) for k in ['SYNCHROTRON', 'BREMSSTRAHLUNG', 'COMPTON']}
    nu = 10.**f['output/lnu'][()] * ME * CL**2 / HPL   # lnu = log10(h nu / m_e c^2)
    om = f['output/dOmega'][()]
    # angle average: sum_theta nuLnu * dOmega / 4pi   (nuLnu is stored in L_sun)
    comp = np.einsum('kij,j->ki', f['output/nuLnu'][()] * LSUN, om) / (4 * np.pi)
    stats = {k: f['output/' + k][()] for k in ['Nmade', 'Nrecorded', 'Nscattered', 'L']}
    Lcomp = f['output/Lcomponent'][()] if 'Lcomponent' in f['output'] else None

synch, brems = comp[0], comp[4]
compton = comp[[1, 2, 3, 5, 6, 7]].sum(axis=0)
total = comp.sum(axis=0)
curves = {'Synchrotron': synch, 'Compton': compton, 'Bremsstrahlung': brems, 'Total Spectrum': total}
to_jy = lambda y: y / nu / (4 * np.pi * (a.distance_pc * PC)**2) * 1e23

dlnu = np.diff(np.log(nu)).mean()
print('flags', flags, '| Nmade', stats['Nmade'], '| Nscattered', stats['Nscattered'])
for k, y in curves.items():
    print(f'{k:15s} L = {y.sum() * dlnu:.4e} erg/s')
if stats['Nscattered'] == 0:
    print('WARNING: no scattered superphotons -> Compton curve is empty (check fit_bias / COMPTON flag)')

np.savetxt(a.out / 'spectrum-components.csv',
           np.column_stack([nu] + [to_jy(y) for y in curves.values()]), delimiter=',', comments='',
           header='frequency_Hz,' + ','.join(f'Fnu_{k.split()[0]}_Jy' for k in curves))

style = {'Synchrotron': ('#d62728', '-'), 'Compton': ('#2ca02c', '-'),
         'Bremsstrahlung': ('#1f77b4', '-'), 'Total Spectrum': ('k', '--')}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout='constrained')
for ax, conv, ylab in [(axes[0], lambda y: y, r'$\nu L_\nu$ [erg s$^{-1}$]'),
                       (axes[1], to_jy, rf'$F_\nu$ [Jy] at {a.distance_pc:g} pc')]:
    for k, y in curves.items():
        c, ls = style[k]
        v = conv(y)
        ax.loglog(nu, np.where(y > 0, v, np.nan), color=c, ls=ls, lw=1.4, label=k)
    ax.set(xlabel=r'$\nu$ [Hz]', ylabel=ylab, xlim=(1e8, 1e24))
    ax.grid(alpha=.25)
axes[1].legend()
fig.suptitle(f'igrmonty components {a.label}  (Nmade={stats["Nmade"]:,}, Nscattered={stats["Nscattered"]:,})')
for ext in ['png', 'pdf']:
    fig.savefig(a.out / f'three-components.{ext}', dpi=170)
print('Saved', a.out / 'three-components.png')
