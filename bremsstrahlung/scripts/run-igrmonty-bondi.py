#!/usr/bin/env python3
"""KHARMA Bondi -> audited iharm input -> CPU igrmonty free-free spectrum.

Requires harmenv. Uses the configured igrmonty-bondi binary, pure H, B=0,
pressure-based Ti/Te (default 1), thermal electrons, native Kirchhoff absorption,
and GR photon propagation. No Compton scattering or radiation feedback.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
from radiation_common import constants, run_logged
OUT = ROOT/'work'
OUT.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(OUT / '.matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(OUT / '.cache'))
import h5py
import numpy as np
import pyharm
from pyharm.io.iharm3d_header import write_hdr






def convert(dump, target):
    # KHARMA B=0 files omit B and may append entropy: never copy its raw
    # primitive array into an 8-field reader. Assemble the required order.
    shape = np.asarray(dump['RHO']).shape
    prims = np.stack([np.asarray(dump[key], dtype=np.float64)
                      for key in ('RHO', 'UU', 'U1', 'U2', 'U3')]
                     + [np.zeros(shape)] * 3, axis=-1)
    if not np.isfinite(prims).all() or np.any(prims[..., :2] <= 0):
        raise ValueError('Nonfinite input or nonpositive density/internal energy')
    if str(dump['coordinates']).lower() != 'mks' or float(dump['a']) != 0:
        raise ValueError('This baseline is restricted to a=0, MKS Bondi data')
    dump.params['n_prim'] = 8
    dump.params['prim_names'] = ['RHO', 'UU', 'U1', 'U2', 'U3', 'B1', 'B2', 'B3']
    with h5py.File(target, 'w') as f:
        write_hdr(dump.params, f)
        f['prims'] = prims
        f['t'] = float(dump['t'])
        f['dt'] = float(dump.params.get('dt', 0.1))
        f['header/has_electrons'] = np.int32(0)
        f['header/has_radiation'] = np.int32(0)
        f.require_group('extras')
        f.attrs['conversion'] = 'KHARMA MKS primitives: rho,u,utilde1,utilde2,utilde3,0,0,0'
    return prims


def validate_reader(dump, audit, c, rho_unit, ratio):
    rows = np.loadtxt(audit, delimiter=',', skiprows=1)
    shape = np.asarray(dump['RHO']).shape
    expected_count = int(np.prod(shape))
    if rows.shape != (expected_count, 26):
        raise ValueError(f'Unexpected audit shape {rows.shape}')
    ne = rows[:, 3].reshape(shape)
    theta = rows[:, 4].reshape(shape)
    ucon = rows[:, 6:10].T.reshape((4,)+shape)
    gcov = rows[:, 10:].T.reshape((4, 4)+shape)
    expected_ne = np.asarray(dump['RHO']) * rho_unit/c['MP']
    expected_theta = (float(dump['gam'])-1)*np.asarray(dump['UU'])/np.asarray(dump['RHO']) * c['MP']/c['ME']/(1+ratio)
    results = {
        'ne_max_relative_error': float(np.max(np.abs(ne/expected_ne-1))),
        'thetae_max_relative_error': float(np.max(np.abs(theta/expected_theta-1))),
        'ucon_max_scaled_error': float(np.max(np.abs(ucon-dump['ucon']) / (1+np.abs(dump['ucon'])))),
        'gcov_max_scaled_error': float(np.max(np.abs(gcov-dump['gcov']) / (1+np.abs(dump['gcov'])))),
        'four_velocity_normalization_error': float(np.max(np.abs(np.einsum('abijk,aijk,bijk->ijk', gcov, ucon, ucon)+1))),
        'magnetic_field_max_G': float(np.max(np.abs(rows[:, 5]))),
        'temperature_K_range': [float(x) for x in (theta.min()*c['ME']*c['CL']**2/c['KBOL'], theta.max()*c['ME']*c['CL']**2/c['KBOL'])],
        'thetae_range': [float(theta.min()), float(theta.max())],
        'zones': expected_count,
    }
    for name in ('ne_max_relative_error','thetae_max_relative_error', 'ucon_max_scaled_error',
                 'gcov_max_scaled_error','four_velocity_normalization_error'):
        if results[name] > 1e-8:
            raise ValueError(f'C/Python fluid mismatch: {name}={results[name]}')
    if not (0.001 <= theta.min() and theta.max() < 1000) or results['magnetic_field_max_G'] != 0:
        raise ValueError('Temperature clipping or nonzero B would change this model')
    return results


def spherical_reference(dump, c, rho_unit, rg, ratio, nu):
    """Independent angular quadrature of B2 emission and Schwarzschild escape.

    Uses the actual cells, including angular variations. Assumes purely radial
    motion; ignores absorption. Emissivity matches upstream B2 (not the older
    G=1 Python baseline). This checks MC normalization, capture and Doppler/GR
    energy shifts without reusing photon propagation or packet weights.
    """
    r = np.asarray(dump['r']).ravel()
    ur = np.asarray(dump['ucon_base'][1]).ravel()
    transverse = np.sqrt((np.asarray(dump['r'])*dump['ucon_base'][2])**2
                         +(np.asarray(dump['r'])*np.sin(dump['th'])*dump['ucon_base'][3])**2)
    if np.max(transverse) > 1e-2:
        raise ValueError('Spherical reference requires approximately radial motion')
    ne = np.asarray(dump['RHO']).ravel()*rho_unit/c['MP']
    theta = (float(dump['gam'])-1)*np.asarray(dump['UU']).ravel()/np.asarray(dump['RHO']).ravel()*c['MP']/c['ME']/(1+ratio)
    alpha2 = 1-2/r
    utminus = np.sqrt(alpha2+ur*ur)
    v = ur/utminus
    mu_static_cut = -np.sqrt(np.maximum(1-27*alpha2/(r*r),0))
    mu_cut = (mu_static_cut-v)/(1-v*mu_static_cut)
    gx,gw = np.polynomial.legendre.leggauss(16)
    mu = (1+mu_cut[:,None])/2+(1-mu_cut[:,None])/2*gx
    # Probability weights dmu/2 for locally isotropic emission.
    weight = (1-mu_cut[:,None])/4*gw
    shift = utminus[:,None]+ur[:,None]*mu
    alpha_fs = 1/137.036
    re = c['EE']**2/(c['ME']*c['CL']**2)
    fei = 9*theta/(2*np.pi)*(np.log(1.123*theta+.48)+1.5)
    fee = 24*theta*(np.log(2*.5616*theta)+1.28)
    low = theta<1
    t = theta[low]
    fei[low] = 4*np.sqrt(2*t/np.pi**3)*(1+1.781*t**1.34)
    fee[low] = 20/9/np.sqrt(np.pi)*(44-3*np.pi**2)*t**1.5*(1+1.1*t+t*t-1.25*t**2.5)
    q = ne*ne*alpha_fs*c['ME']*c['CL']**3*(c['SIGMA_THOMSON']*fei+re*re*fee)
    volume = np.asarray(dump['gdet']).ravel()*float(dump['dx1'])*float(dump['dx2'])*float(dump['dx3'])*rg**3
    te = theta*c['ME']*c['CL']**2/c['KBOL']
    pref = c['HPL']/(c['KBOL']*te)
    def kernel(x):
        gaunt = np.where(x>1,np.sqrt(3/(np.pi*x)),np.sqrt(3)/np.pi*np.log(4/.577/x))
        return np.exp(-x)*gaunt
    escaping = []
    local = []
    for frequency in nu:
        x = frequency*pref[:,None]/shift
        # invariant four-volume sqrt(-g) d^3x dt, and E_inf/E_emit=shift.
        escaping.append(float(np.sum(frequency*q[:,None]*pref[:,None]*kernel(x)*weight*volume[:,None])))
        local.append(float(np.sum(frequency*q*pref*kernel(frequency*pref)*volume)))
    return np.asarray(escaping),np.asarray(local)


def plot_spectrum(path, out, c, distance_pc, ratio, dump, rho_unit, rg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with h5py.File(path) as f:
        nu = 10.**f['output/lnu'][()] * c['ME']*c['CL']**2/c['HPL']
        omega = f['output/dOmega'][()]
        raw = f['output/nuLnu'][()] * c['LSUN']
        # Each angular bin holds isotropic-equivalent nuLnu. Solid-angle
        # averaging yields total escaping luminosity per logarithmic frequency.
        components = np.einsum('kij,j->ki', raw, omega)/(4*np.pi)
        total = components.sum(axis=0)
        expected_flags = {'SYNCHROTRON':0, 'BREMSSTRAHLUNG':2, 'COMPTON':0}
        for key,val in expected_flags.items():
            if int(f['params/'+key][()]) != val:
                raise ValueError(f'Unexpected radiation switch: {key}')
        dlne = 0.25
        luminosity = float(np.sum(total)*dlne)
        reported = float(f['output/L'][()])
        stats = {key: int(f['output/'+key][()]) for key in ('Nmade','Nrecorded','Nscattered')}
        stats.update({'luminosity_erg_s':luminosity,'reported_luminosity_erg_s':reported,
                      'temperature_unit':float(f['params/Thetae_unit'][()]),
                      'ne_unit_cm3':float(f['params/Ne_unit'][()]),
                      'rho_unit_g_cm3':float(f['params/RHO_unit'][()]),
                      'radiation_flags':expected_flags})
        # Upstream components 0:4 are synchrotron, 4:8 bremsstrahlung;
        # within each group, bins mean zero, one, two, >two scatterings.
        if not np.isfinite(raw).all() or np.any(raw < 0) or not luminosity > 0:
            raise ValueError('Invalid or empty spectrum')
        if stats['Nscattered'] != 0 or np.any(components[:4]) or np.any(components[5:]):
            raise ValueError('Unexpected synchrotron or scattered photons')
        if not np.isclose(luminosity,reported,rtol=1e-12):
            raise ValueError('Spectrum luminosity integration does not match the C report')
        stats['peak_frequency_Hz'] = float(nu[np.argmax(total)])
        stats['solid_angle_sum_sr'] = float(omega.sum())
    reference,local = spherical_reference(dump,c,rho_unit,rg,ratio,nu)
    stats['reference_escaping_luminosity_erg_s'] = float(reference.sum()*.25)
    stats['reference_local_luminosity_erg_s'] = float(local.sum()*.25)
    stats['MC_reference_luminosity_fractional_difference'] = luminosity/stats['reference_escaping_luminosity_erg_s']-1
    if abs(stats['MC_reference_luminosity_fractional_difference']) > .2:
        raise ValueError('Pilot MC differs from independent spherical escape quadrature by >20%')
    flux = total/(4*np.pi*(distance_pc*3.0856775814913673e18)**2)
    np.savetxt(out/'spectrum.csv', np.column_stack((nu,total,flux,reference,local)), delimiter=',',
               header='frequency_Hz,nuLnu_escape_erg_s,nuFnu_angle_averaged_erg_s_cm2,nuLnu_spherical_GR_reference_erg_s,nuLnu_local_emission_erg_s', comments='')
    plt.rcParams.update({'font.size':11})
    fig,ax = plt.subplots(figsize=(8.5,5.4),layout='constrained')
    ax.loglog(nu, np.where(total>0,total,np.nan), color='#2563b9',lw=1.8,
              label='Thermal bremsstrahlung: GR transport + absorption')
    ax.loglog(nu,reference,'--',color='#e87924',lw=1.5,label='Independent spherical GR reference (no absorption)')
    ax.loglog(nu,local,':',color='#777777',lw=1.2,label='Local emission integral, same emissivity (no transport)')
    ax.set(xlabel=r'Frequency $\nu$ [Hz]', ylabel=r'Escaping $\nu L_\nu$ [erg s$^{-1}$]',
           title=f'CPU igrmonty / unmagnetized Bondi / $T_i/T_e={ratio:g}$')
    ax.set_xlim(1e10,1e23)
    ax.set_ylim(total.max()*1e-8,total.max()*3)
    ax.grid(True,which='major',alpha=.2)
    ax.legend(fontsize=9)
    ax.text(.025,.04,f"Actual photon packets: {stats['Nmade']:,}; escaped: {stats['Nrecorded']:,}\n"
            'Emission: 3-30 rg; B=0; no Compton scattering; fixed fluid snapshot',
            transform=ax.transAxes,fontsize=9)
    fig.savefig(out/'spectrum.png',dpi=180)
    plt.close(fig)
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT/'bremsstrahlung/data/hydro-final.phdf')
    p.add_argument('--source',type=Path,default=Path(os.environ.get('IGRMONTY_SOURCE', str(Path(__file__).resolve().parents[2]/'external/igrmonty'))))
    p.add_argument('--units',type=Path,default=ROOT/'configs/bondi-physical-units.json')
    p.add_argument('--photons',type=int,default=20000,help='Target emitted superphotons (actual stochastic count differs)')
    p.add_argument('--seed',type=int,default=20261106)
    p.add_argument('--ti-te',type=float,default=1.)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.photons<1000 or args.ti_te<=0:
        p.error('Use at least 1000 photon packets and a positive Ti/Te')
    if Path(sys.prefix).name!='harmenv':
        p.error('Activate harmenv before running this script')
    source=args.source.expanduser().resolve()
    binary=source/'igrmonty-bondi'
    if not binary.is_file():
        p.error('Build igrmonty-bondi with build-igrmonty.sh first')
    stamp=datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out=(args.output or OUT/'igrmonty-bondi'/f'run-{stamp}').expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        p.error('Choose a new or empty output directory to preserve previous runs')
    out.mkdir(parents=True,exist_ok=True)
    print('Output directory:',out,flush=True)
    units=json.loads(args.units.read_text())
    c=constants(source)
    mbh=float(units['black_hole_mass_Msun'])
    rg=c['GNEWT']*mbh*c['MSUN']/c['CL']**2
    rho_unit=float(units['density_unit_g_cm3'])
    mass_unit=rho_unit*rg**3
    input_path=args.input.expanduser().resolve()
    with h5py.File(input_path) as raw:
        text=raw['Input'].attrs['File']
        if isinstance(text,bytes):
            text=text.decode()
        block=re.search(r'<b_field>\s*(.*?)(?=\n<)',text,re.S)
        if not block or not re.search(r'^solver\s*=\s*none\b',block.group(1),re.M):
            p.error('This converter requires KHARMA output with b_field/solver=none')
    dump=pyharm.load_dump(str(input_path))
    converted=out/'bondi-iharm.h5'
    convert(dump,converted)
    # Relative data/output names avoid the legacy reader's 255-byte string limit.
    par=out/'bondi.par'
    # Native Ns is approximately the packet count per natural-log frequency
    # interval, rather than the total. Convert the convenient CLI total here.
    native_ns = max(1, round(args.photons/np.log(1e24/1e8)))
    par.write_text(f'fit_bias 0\nbias 1\nNs {native_ns}\nseed {args.seed}\n'
                   f'MBH {mbh:.17g}\nM_unit {mass_unit:.17g}\nTP_OVER_TE {args.ti_te:.17g}\n'
                   'dump bondi-iharm.h5\nspectrum spectrum.h5\n')
    shutil.copy2(source/'src/gff_ei_bremss.dat',out/'gff_ei_bremss.dat')
    env=os.environ.copy()
    # Upstream Gaunt interpolation uses mutable shared accelerators. Keep this
    # validated baseline single-threaded until a parallel implementation is checked.
    env['OMP_NUM_THREADS']='1'
    env['OMP_PROC_BIND']='false'
    env.pop('IGRMONTY_FLUID_AUDIT',None)
    audit_env=dict(env,IGRMONTY_FLUID_AUDIT='fluid-audit.csv')
    run_logged([binary,'-par','bondi.par'],out,audit_env,out/'reader.log')
    checks=validate_reader(dump,out/'fluid-audit.csv',c,rho_unit,args.ti_te)
    print('C reader matches pyharm: density, temperature, metric and four-velocity.',flush=True)
    run_logged([binary,'-par','bondi.par'],out,env,out/'run.log')
    stats=plot_spectrum(out/'spectrum.h5',out,c,float(units['distance_pc']),args.ti_te,dump,rho_unit,rg)
    if stats['Nmade'] < args.photons*0.3:
        raise ValueError('Too few photon packets: check the emissivity/sampling weight floor')
    result={
        'status':'CPU bremsstrahlung GR-transfer pilot; Monte Carlo convergence pending',
        'source_repository':'https://github.com/AFD-Illinois/igrmonty',
        'source_version':json.loads((source/'source-version.json').read_text()),
        'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),
        'input_phdf':str(input_path),'snapshot_time_code':float(dump['t']),
        'black_hole_mass_Msun':mbh,'rho_unit_g_cm3':rho_unit,'length_unit_cm':rg,'mass_unit_g':mass_unit,
        'length_difference_from_earlier_baseline_fraction':rg/units['length_unit_cm']-1,
        'Ti_over_Te':args.ti_te,'electron_model':'pure-H thermal, pressure-based p/(ne kB(1+Ti/Te))',
        'geometry':'a=0 MKS, KHARMA cells; fixed snapshot; vacuum outside simulation domain',
        'emission_region_rg':[float(dump['r_in']),float(dump['r_out'])],
        'absorption':'native thermal Kirchhoff opacity jnu/Bnu; not disabled',
        'photon_capture_stop_rg':2.*1.05,'outer_record_radius_rg':1100.,
        'threads':1,'seed':args.seed,'target_photons':args.photons,'native_Ns_parameter':native_ns,
        'fluid_audit':checks,'spectrum':stats,
        'limitations':['No Compton scattering or synchrotron in this build',
                       'No radiation feedback; single snapshot fast-light',
                       'Emission restricted to simulated 3-30 rg; no added inner or outer gas',
                       'Finite photon statistics; no claim of converged publication spectrum'],
    }
    (out/'validation.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(stats,indent=2),flush=True)
    print('Plot:',out/'spectrum.png',flush=True)


if __name__=='__main__':
    main()
