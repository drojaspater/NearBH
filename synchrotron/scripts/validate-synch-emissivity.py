#!/usr/bin/env python3
"""Check native point emissivity and angle integration against direct Python evaluation."""
from pathlib import Path
import json,re
import numpy as np
from scipy.special import kv
OUT=Path(__file__).resolve().parents[2]/'work'
r=OUT/'synchrotron-bondi'
s=(r/'igrmonty-synch-src/src/constants.h').read_text()
c={k:float(re.search(r'#define\s+'+k+r'\s+\(\s*([\deE.+-]+)',s).group(1)) for k in ['ME','EE','CL']}
d=np.genfromtxt(r/'emissivity-check.csv',delimiter=',',names=True)
def jnu(nu,ne,te,B,mu):
 ns=c['EE']*B*te**2/(9*np.pi*c['ME']*c['CL'])*np.sqrt(1-mu**2)
 x=nu/ns
 return np.sqrt(2)*np.pi*c['EE']**2*ne*ns/(3*c['CL']*kv(2,1/te))*(np.sqrt(x)+2**(11/12)*x**(1/6))**2*np.exp(-x**(1/3))
point=jnu(d['nu_Hz'],d['ne'],d['thetae'],d['B_G'],np.cos(d['angle_rad']))
g,w=np.polynomial.legendre.leggauss(128)
integ=2*np.pi*np.sum(jnu(d['nu_Hz'][:,None],d['ne'][:,None],d['thetae'][:,None],d['B_G'][:,None],g)*w,axis=1)
point_error=float(np.max(abs(d['jnu_C']/point-1)))
int_error=float(np.max(abs(d['int_jnu_C']/integ-1)))
# Explicit scaling property at fixed nu/B: jnu is linear in density and field strength.
a=jnu(1e13,1e9,50.,100.,.5)
b=jnu(2e13,3e9,50.,200.,.5)
scale_error=float(abs(b/a/6-1))
result=dict(probes=len(d),point_jnu_max_relative_error=point_error,
 angle_integrated_jnu_max_relative_error=int_error,ne_B_scaling_relative_error=scale_error,
 method='Direct SciPy K2 and 128-point angular quadrature of the same thermal fit, compared with actual compiled C emissivity and its lookup tables.',
 scope='Checks formula transcription, selected radiation branch, angular normalization and lookup interpolation. Does not validate the fit against exact cyclo-synchrotron physics or validate geodesic transfer.')
assert point_error<1e-3 and int_error<.02 and scale_error<1e-12, result
(r/'emissivity-validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
