#!/usr/bin/env python3
"""Make a configured copy of upstream igrmonty (commit 5b4e797) for the NearBH Bondi runs.

Reproduces, from the information stored in the feature/synchrotron spectra, the local
changes used for the bremsstrahlung and synchrotron results (checked: same L, Nmade and
Nrecorded to the last digit), and lets you choose the radiation processes.

Usage:
  python configure-igrmonty.py --source external/igrmonty --dest work/igrmonty-compton \
         --synch 1 --brems 2 --compton 1
"""
import argparse
import shutil
from pathlib import Path


def sub(path, old, new):
    s = path.read_text()
    if new and new in s and old not in s:
        return  # already applied
    assert s.count(old) == 1, f'{path}: expected exactly one "{old.strip()}"'
    path.write_text(s.replace(old, new))


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--source', type=Path, required=True, help='clean igrmonty clone at commit 5b4e797')
p.add_argument('--dest', type=Path, required=True, help='new folder for the configured copy')
p.add_argument('--synch', type=int, default=1, choices=[0, 1])
p.add_argument('--brems', type=int, default=2, choices=[0, 1, 2, 3])
p.add_argument('--compton', type=int, default=1, choices=[0, 1])
a = p.parse_args()

if a.dest.exists():
    raise SystemExit(f'{a.dest} already exists; choose a new folder')
shutil.copytree(a.source, a.dest, ignore=shutil.ignore_patterns('.git', 'build*'))
d = a.dest
h, c = d/'model/iharm/model.h', d/'model/iharm/model.c'

# 1) CMake: upstream puts model/template before model/$MODEL in the include path, so
#    the template model.h (12 angle bins, no Compton, WEIGHT_MIN=1e28) silently wins.
sub(d/'CMakeLists.txt', 'add_executable(grmonty ${EXE_NAME_SRC})\n',
    'add_executable(grmonty ${EXE_NAME_SRC})\n'
    'target_include_directories(grmonty BEFORE PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/model/${MODEL})\n')
# 2) Radiation processes and minimum superphoton weight (low-luminosity 10 Msun source).
sub(h, '#define SYNCHROTRON (1)', f'#define SYNCHROTRON ({a.synch})')
sub(h, '#define BREMSSTRAHLUNG (1)', f'#define BREMSSTRAHLUNG ({a.brems})')
sub(h, '#define COMPTON (1)', f'#define COMPTON ({a.compton})')
sub(h, '#define WEIGHT_MIN (1.e28)', '#define WEIGHT_MIN (1.e10)')
# 3) Electrons: fixed Tp/Te read from the .par file, Theta_e = (gam-1) u/rho m_p/m_e/(1+Tp/Te),
#    pure hydrogen n_e = rho/m_p (as in the bremsstrahlung and synchrotron results).
sub(c, '#define USE_FIXED_TPTE (0)', '#define USE_FIXED_TPTE (1)')
sub(c, '#define USE_MIXED_TPTE (1)', '#define USE_MIXED_TPTE (0)')
sub(c, '    Thetae_unit = 2./3. * MP/ME / (2. + tp_over_te);\n', '')
sub(c, '  } else if (USE_FIXED_TPTE && !USE_MIXED_TPTE) {\n',
       '  } else if (USE_FIXED_TPTE && !USE_MIXED_TPTE) {\n    tp_over_te = params->TP_OVER_TE;\n')
sub(c, '  Ne_unit = RHO_unit/(MP + ME);', '  Ne_unit = RHO_unit/MP;')
# 4) Keep the innermost 9 radial zones (upstream zeroes them; our domain starts at 3 r_g).
sub(c, '  if(sig > 1. || i < 9) {', '  if(sig > 1.) {')
# 5) 'seed' is an int in par.h but upstream reads it as a double.
sub(d/'src/par.c', 'read_param(line, "seed", &(params->seed), TYPE_DBL);',
                   'read_param(line, "seed", &(params->seed), TYPE_INT);')
# 6) Thermal (Maxwell-Juttner) electrons everywhere. Upstream default is the variable-kappa
#    model (Ball+2016); for these weakly magnetized flows kappa > 7 everywhere, so the
#    emission is already thermal, but the Compton kernel and the hot cross-section table
#    (770 kappa values, very slow to generate) would still use kappa electrons.
sub(d/'src/model_radiation.h', '#define MODEL_EDF EDF_KAPPA_VARIABLE', '#define MODEL_EDF EDF_MAXWELL_JUTTNER')
(d/'NEARBH_CONFIGURED').write_text(f'SYNCHROTRON={a.synch} BREMSSTRAHLUNG={a.brems} COMPTON={a.compton}\n')
print('Configured copy:', d, f'(SYNCHROTRON={a.synch}, BREMSSTRAHLUNG={a.brems}, COMPTON={a.compton})')
