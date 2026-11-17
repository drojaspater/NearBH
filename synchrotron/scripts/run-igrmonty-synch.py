#!/usr/bin/env python3
"""Audited KHARMA magnetized Bondi -> thermal synchrotron, no Compton/brems."""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'work'
OUT.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(OUT/'.matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(OUT/'.cache'))
import h5py
import numpy as np
import pyharm
from pyharm.io.iharm3d_header import write_hdr
sys.path.insert(0, str(ROOT/'scripts'))
import radiation_common as base


def convert(dump, path, b_scale=1.):
    if dump['coordinates'].lower() != 'mks' or float(dump['a']) != 0:
        raise ValueError('Only a=0 MKS supported by this workflow')
    prims = np.concatenate([np.stack([dump[k] for k in ('RHO','UU','U1','U2','U3')],axis=-1),
                            np.moveaxis(dump['B'],0,-1)*b_scale],axis=-1).astype(np.float64)
    if not np.isfinite(prims).all() or np.any(prims[...,:2] <= 0):
        raise ValueError('Invalid primitives')
    dump.params.update(n_prim=8,prim_names=['RHO','UU','U1','U2','U3','B1','B2','B3'])
    with h5py.File(path,'w') as f:
        write_hdr(dump.params,f)
        f['prims'] = prims
        f['t'] = float(dump['t'])
        f['dt'] = float(dump.params.get('dt',.1))
        f['header/has_electrons'] = np.int32(0)
        f['header/has_radiation'] = np.int32(0)
        f.require_group('extras')
        f.attrs['conversion']='rho,u,utilde1,utilde2,utilde3,B1,B2,B3 in native MKS basis; code units'
        f.attrs['magnetic_b_scale']=b_scale


def audit(dump,path,c,rho0,ratio,b_scale=1.):
    rows=np.loadtxt(path,delimiter=',',skiprows=1)
    shape=dump['RHO'].shape
    assert rows.shape==(np.prod(shape),26)
    for col in range(3):
        expected=np.indices(shape)[col].ravel()
        np.testing.assert_array_equal(rows[:,col],expected)
    expected_ne=dump['RHO']*rho0/c['MP']
    expected_theta=(float(dump['gam'])-1)*dump['UU']/dump['RHO']*c['MP']/c['ME']/(1+ratio)
    expected_B=np.sqrt(dump['bsq'])*c['CL']*np.sqrt(4*np.pi*rho0)*b_scale
    tests={
      'ne_relative_error':np.max(abs(rows[:,3].reshape(shape)/expected_ne-1)),
      'thetae_relative_error':np.max(abs(rows[:,4].reshape(shape)/expected_theta-1)),
      'B_relative_error':np.max(abs(rows[:,5].reshape(shape)/expected_B-1)),
      'ucon_scaled_error':np.max(abs(rows[:,6:10].T.reshape((4,)+shape)-dump['ucon'])/(1+abs(dump['ucon']))),
      'gcov_scaled_error':np.max(abs(rows[:,10:].T.reshape((4,4)+shape)-dump['gcov'])/(1+abs(dump['gcov']))),
    }
    if max(tests.values())>1e-8:
        raise ValueError(f'C/Python reader mismatch: {tests}')
    if np.max(dump['sigma'])*b_scale**2 >= 1 or np.min(expected_theta)<.001 or np.max(expected_theta)>=1000:
        raise ValueError('Native sigma/temperature cutoff would alter emission')
    tests={k:float(v) for k,v in tests.items()}
    tests.update(B_G_range=[float(expected_B.min()),float(expected_B.max())],
                 thetae_range=[float(expected_theta.min()),float(expected_theta.max())],
                 electron_temperature_K_range=[float(x*c['ME']*c['CL']**2/c['KBOL']) for x in [expected_theta.min(),expected_theta.max()]],
                 ne_cm3_range=[float(expected_ne.min()),float(expected_ne.max())],
                 sigma_max=float(np.max(dump['sigma']))*b_scale**2)
    return tests


def spectrum(path,out,c,D,b_scale=1.,snapshot_t=50.):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with h5py.File(path) as f:
        flags={k:int(f['params/'+k][()]) for k in ['SYNCHROTRON','BREMSSTRAHLUNG','COMPTON']}
        assert flags==dict(SYNCHROTRON=1,BREMSSTRAHLUNG=0,COMPTON=0), flags
        nu=10.**f['output/lnu'][()]*c['ME']*c['CL']**2/c['HPL']
        omega=f['output/dOmega'][()]
        components=np.einsum('kij,j->ki',f['output/nuLnu'][()]*c['LSUN'],omega)/(4*np.pi)
        total=components.sum(axis=0)
        assert np.isfinite(total).all() and np.all(total>=0) and total.max()>0
        assert np.all(components[1:]==0), 'Only unscattered synchrotron expected'
        stats={k:int(f['output/'+k][()]) for k in ['Nmade','Nrecorded','Nscattered']}
        assert stats['Nscattered']==0
        dlne=float(np.diff(np.log(nu)).mean())
        L=float(total.sum()*dlne)
        assert np.isclose(L,float(f['output/L'][()]),rtol=1e-12)
        stats.update(luminosity_erg_s=L,peak_frequency_nuLnu_Hz=float(nu[np.argmax(total)]),
                     radiation_flags=flags,frequency_bin_dlnnu=dlne,solid_angle_sum_sr=float(omega.sum()))
        # Saved optical depth is a weighted average of escaping packets in each bin.
        if 'tau_abs' in f['output']:
            tau=np.asarray(f['output/tau_abs'][()])
            stats['max_saved_escaping_bin_mean_tau_abs']=float(np.nanmax(tau))
    Fnu=total/nu/(4*np.pi*(D*3.0856775814913673e18)**2)*1e23
    np.savetxt(out/'spectrum.csv',np.column_stack([nu,total,Fnu]),delimiter=',',comments='',
               header='frequency_Hz,nuLnu_escape_erg_s,Fnu_angle_averaged_Jy')
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for ax,y,ylabel in [(axes[0],total,r'$\nu L_\nu$ [erg s$^{-1}$]'),(axes[1],Fnu,r'$F_\nu$ [Jy]')]:
        ax.loglog(nu,np.where((y>0)&(nu>=1e10),y,np.nan),color='#b33b26',lw=1.3)
        ax.loglog(nu,np.where((y>0)&(nu<1e10),y,np.nan),':',color='#b33b26',lw=1.0)
        ax.axvspan(1e8,1e10,color='gray',alpha=.12)
        ax.set(xlabel=r'Frequency $\nu$ [Hz]',ylabel=ylabel,xlim=(1e8,1e19),ylim=(y.max()*1e-7,y.max()*4))
        ax.grid(alpha=.2)
    fig.suptitle(f'Thermal synchrotron / GR transport + self-absorption / D={D:g} pc\n'
                 f'Bondi snapshot t={snapshot_t:g}; B scale={b_scale:g}; {stats["Nmade"]:,} packets\n'
                 'Shaded/dotted low-frequency MC not validated; no Compton or bremsstrahlung',fontsize=10)
    for ext in ['png','svg']:
        fig.savefig(out/f'spectrum.{ext}',dpi=180)
    plt.close(fig)
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--photons',type=int,default=100000)
    p.add_argument('--seed',type=int,default=20261113)
    p.add_argument('--ti-te',type=float,default=1.)
    p.add_argument('--b-scale',type=float,default=1.,help='Scale B only in the radiation input; gas and field topology stay fixed. Sensitivity experiment, not new MHD evolution.')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if Path(sys.prefix).name!='harmenv': p.error('Activate harmenv')
    if args.photons<1000 or args.ti_te<=0 or not np.isfinite(args.b_scale) or args.b_scale<=0: p.error('photons>=1000; Ti/Te>0; finite B scale>0 required')
    root=OUT/'synchrotron-bondi'
    source=root/'igrmonty-synch-src'
    binary=root/'igrmonty-synch'
    if not binary.is_file(): p.error('Run build-igrmonty-synch.sh first')
    out=(args.output or root/f'radiation-{datetime.datetime.now():%Y%m%d-%H%M%S-%f}').resolve()
    if out.exists() and any(out.iterdir()): p.error('Choose a new/empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    units=json.loads((ROOT/'configs/bondi-physical-units.json').read_text())
    c=base.constants(source)
    rg=c['GNEWT']*units['black_hole_mass_Msun']*c['MSUN']/c['CL']**2
    rho0=units['density_unit_g_cm3']
    dump=pyharm.load_dump(str(args.input.resolve()))
    convert(dump,out/'bondi-iharm.h5',args.b_scale)
    ns=max(1,round(args.photons/np.log(1e24/1e8)))
    (out/'bondi.par').write_text(f'fit_bias 0\nbias 1\nNs {ns}\nseed {args.seed}\n'
      f'MBH {units["black_hole_mass_Msun"]:.17g}\nM_unit {rho0*rg**3:.17g}\nTP_OVER_TE {args.ti_te:.17g}\n'
      'dump bondi-iharm.h5\nspectrum spectrum.h5\n')
    env=dict(os.environ,OMP_NUM_THREADS='1',OMP_PROC_BIND='false')
    env.pop('IGRMONTY_FLUID_AUDIT',None)
    base.run_logged([binary,'-par','bondi.par'],out,dict(env,IGRMONTY_FLUID_AUDIT='fluid-audit.csv'),out/'reader.log')
    checks=audit(dump,out/'fluid-audit.csv',c,rho0,args.ti_te,args.b_scale)
    print('C reader matches pyharm: ne, Te, B, four-velocity and metric.',flush=True)
    base.run_logged([binary,'-par','bondi.par'],out,env,out/'run.log')
    matched=re.search(r'Monte Carlo RNG seed: (\d+)',(out/'run.log').read_text())
    if not matched or int(matched.group(1))!=args.seed:
        raise ValueError('Actual C random seed does not match requested seed')
    stats=spectrum(out/'spectrum.h5',out,c,units['distance_pc'],args.b_scale,float(dump['t']))
    result=dict(status='Finite-time magnetized Bondi synchrotron pilot; no statistical convergence claim',
      input_phdf=str(args.input.resolve()),input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
      snapshot_time_code=float(dump['t']),binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
      source_manifest=str(root/'source-manifest.json'),black_hole_mass_Msun=units['black_hole_mass_Msun'],
      rho_unit_g_cm3=rho0,length_unit_cm=rg,distance_pc=units['distance_pc'],Ti_over_Te=args.ti_te,
      magnetic_b_scale=args.b_scale,converted_input_sha256=hashlib.sha256((out/'bondi-iharm.h5').read_bytes()).hexdigest(),
      experiment=('Original evolved MHD snapshot' if args.b_scale==1. else 'Fixed-gas sensitivity: B scaled only; no MHD re-evolution or force rebalancing'),
      magnetic_unit_G=c['CL']*np.sqrt(4*np.pi*rho0),seed=args.seed,actual_seed=int(matched.group(1)),target_photons=args.photons,native_Ns=ns,
      threads=1,fluid_audit=checks,spectrum=stats,
      physics='Thermal Maxwell-Juttner; pure-H pressure Te; native angle-dependent thermal synchrotron fit; Kirchhoff absorption; GR geodesics; no Compton/brems; fast-light',
      limitations=['Initial Bondi plus field is not a stationary MHD solution','Finite domain 3-30 rg, evolved only to t=50',
                   'Gamma=5/3 and high-temperature one-T postprocessing are approximate','No radiation feedback or electron energy balance',
                   'Angle-averaged flux is not an observer-inclination-specific spectrum','Monte Carlo tails require more statistics'])
    (out/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(stats,indent=2),flush=True)
    print('Output:',out,flush=True)

if __name__=='__main__': main()
