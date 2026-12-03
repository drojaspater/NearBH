#!/usr/bin/env python3
"""KHARMA .phdf snapshot -> iharm file -> igrmonty (synchrotron + bremsstrahlung + Compton)
-> synchrotron / bremsstrahlung / inverse-Compton curves.

Physical scaling is the one used on feature/synchrotron (recovered from its spectrum.h5):
  M_BH = 10 M_sun, rho_unit = 9.61152398217843e-13 g/cm^3, M_unit = rho_unit r_g^3,
  Tp/Te = 1 (fixed), D = 15 pc. The scaling does not depend on the grid resolution.

Example:
  python compton/scripts/run-igrmonty-compton.py \
      --input compton/data/beta100-final.phdf \
      --binary work/igrmonty-compton/build/grmonty \
      --out work/compton-128 --ns 5000 --bias 0.15 --threads 4
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GNEWT, MSUN, CL = 6.6742e-8, 1.989e33, 2.99792458e10      # igrmonty constants.h values

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--input', type=Path, required=True, help='KHARMA .phdf snapshot')
p.add_argument('--binary', type=Path, required=True, help='igrmonty built with SYNCH=1 BREMS=2 COMPTON=1')
p.add_argument('--out', type=Path, required=True, help='new or empty output folder')
p.add_argument('--ns', type=int, default=5000, help='igrmonty Ns (superphotons made ~ 24 x Ns)')
p.add_argument('--bias', type=float, default=0.15, help='bias tuning; aim for Nscattered/Nmade ~ 1-3')
p.add_argument('--fit-bias', action='store_true', help='let igrmonty tune the bias (start --bias low!)')
p.add_argument('--seed', type=int, default=20261203)
p.add_argument('--tp-te', type=float, default=1.)
p.add_argument('--mbh', type=float, default=10.)
p.add_argument('--rho-unit', type=float, default=9.61152398217843e-13)
p.add_argument('--distance-pc', type=float, default=15.)
p.add_argument('--threads', type=int, default=4)
a = p.parse_args()

if a.out.exists() and any(a.out.iterdir()):
    sys.exit(f'{a.out} is not empty; choose a new folder')
a.out.mkdir(parents=True, exist_ok=True)
binary = a.binary.resolve()

subprocess.run([sys.executable, str(HERE / 'kharma_to_iharm.py'), str(a.input.resolve()),
                str(a.out / 'bondi-iharm.h5')], check=True)

rg = GNEWT * a.mbh * MSUN / CL**2
m_unit = a.rho_unit * rg**3
(a.out / 'compton.par').write_text(
    f'fit_bias {int(a.fit_bias)}\nfit_bias_ns {max(1000, a.ns // 3)}\nbias {a.bias:g}\n'
    f'Ns {a.ns}\nseed {a.seed}\nMBH {a.mbh:.17g}\nM_unit {m_unit:.17g}\nTP_OVER_TE {a.tp_te:.17g}\n'
    'dump bondi-iharm.h5\nspectrum spectrum.h5\n')

env = dict(os.environ, OMP_NUM_THREADS=str(a.threads))
with open(a.out / 'run.log', 'w') as log:
    r = subprocess.run([str(binary), '-par', 'compton.par'], cwd=a.out, env=env, stderr=log, stdout=log)
text = (a.out / 'run.log').read_text()
if 'bias was too high' in text:
    sys.exit('igrmonty aborted: bias too high (Nscattered/Nmade > 10). Lower --bias and rerun.')
if r.returncode != 0 or not (a.out / 'spectrum.h5').exists():
    sys.exit(f'igrmonty failed (exit {r.returncode}); see {a.out/"run.log"}')
n_bad = text.count('ERROR!!! bias')
if n_bad:
    print(f'Note: {n_bad} scatterings skipped because the local bias was < 1 (raise --bias if many).')

subprocess.run([sys.executable, str(HERE / 'plot-three-components.py'), str(a.out / 'spectrum.h5'),
                '--distance-pc', str(a.distance_pc), '--out', str(a.out), '--label', a.input.stem], check=True)
